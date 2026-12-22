#!/usr/bin/env python3
"""Static SASS + ELF register-spill and PDL (ACQBULK / .CONSTANT) audit tool.

Parses `cuobjdump --dump-elf` and `cuobjdump --dump-sass` output for CUDA `.o`
files or linked binaries to catch:
  - Nonzero local register spills / stack frames (EIATTR_FRAME_SIZE,
    EIATTR_MIN_STACK_SIZE, SASS LDL / STL ops), distinguishing CALL-guarded
    libdevice ABI frames from actual spills.
  - PDL hazards inside kernels containing ACQBULK (griddepcontrol.wait):
      * LDG.*.CONSTANT non-coherent loads (risk of stale L1 reads across PDL)
      * LDG ops reachable from entry before the first ACQBULK (manual review
        needed to confirm read-only weight origin vs mutable activation)
  - Missing or shifted PREEXIT (griddepcontrol.launch_dependents) / ATOMG /
    MEMBAR.GL instruction counts for before/after regression tracking.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class KernelAudit:
    name: str
    arch: str = ""
    regcount: Optional[int] = None
    frame_size: int = 0
    min_stack_size: int = 0
    param_cbank: Optional[str] = None
    param_cbank_base: Optional[int] = None
    has_call: bool = False
    ldl_count: int = 0
    stl_count: int = 0
    ldl_pcs: List[str] = field(default_factory=list)
    stl_pcs: List[str] = field(default_factory=list)
    ldg_total: int = 0
    ldg_constant_count: int = 0
    ldg_constant_pcs: List[str] = field(default_factory=list)
    ldg_before_acqbulk: int = 0
    ldg_before_acqbulk_pcs: List[str] = field(default_factory=list)
    acqbulk_count: int = 0
    preexit_count: int = 0
    membar_gl_count: int = 0
    atomg_count: int = 0
    atom_acq_rel_count: int = 0

    @property
    def has_pdl(self) -> bool:
        return self.acqbulk_count > 0 or self.preexit_count > 0

    @property
    def has_spill(self) -> bool:
        return self.ldl_count > 0 or self.stl_count > 0

    @property
    def abi_frame_only(self) -> bool:
        return self.frame_size > 0 and self.has_call and not self.has_spill

    @property
    def status(self) -> str:
        if self.has_spill or (self.frame_size > 0 and not self.has_call):
            return "FAIL_SPILL"
        if self.acqbulk_count > 0 and self.ldg_constant_count > 0:
            return "WARN_PDL_CONST"
        if self.abi_frame_only:
            return "WARN_ABI_FRAME"
        return "PASS"


_RE_SASS_ARCH = re.compile(r"code\s+for\s+(sm_[0-9a-z_]+)")
_RE_SASS_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
_RE_SASS_INSN = re.compile(
    r"^\s*(?:/\*([0-9a-fA-F]+)\*/\s*)?(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)(?:\s+(.*))?$"
)
_RE_ELF_SECTION = re.compile(r"\.nv\.info\.(\S+)")
_RE_ELF_ATTR = re.compile(r"Attribute:\s*(EIATTR_[A-Z0-9_]+)")
_RE_ELF_VAL = re.compile(r"Value:\s*(0x[0-9a-fA-F]+|\d+)")
_RE_ELF_REG = re.compile(r"REGCOUNT\s+.*?(?:Value:|regcount[:=])\s*(0x[0-9a-fA-F]+|\d+)", re.I)
_RE_ELF_FRAME = re.compile(r"FRAME_SIZE\s+.*?0x([0-9a-fA-F]+)")
_RE_ELF_STACK = re.compile(r"MIN_STACK_SIZE\s+.*?0x([0-9a-fA-F]+)")
_RE_CBANK_OFFSET = re.compile(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]")
_RE_ELF_CBANK_VAL = re.compile(r"size\s*=\s*(0x[0-9a-fA-F]+|\d+)")
_RE_ELF_HEX_WORDS = re.compile(r"0x([0-9a-fA-F]+)")


def _parse_int(tok: str) -> int:
    return int(tok, 16) if tok.lower().startswith("0x") else int(tok, 10)


def parse_elf_metadata(elf_text: str) -> Dict[str, Dict[str, object]]:
    """Extract EIATTR_REGCOUNT, FRAME_SIZE, MIN_STACK_SIZE, and PARAM_CBANK per function."""
    meta: Dict[str, Dict[str, object]] = {}
    cur_fn: Optional[str] = None
    cur_attr: Optional[str] = None
    in_nv_info = False

    for raw in elf_text.splitlines():
        line = raw.strip()
        if not line:
            continue

        m_sec = _RE_ELF_SECTION.search(line)
        if m_sec and ("Section:" in line or "section" in line or line.startswith(".nv.info.")):
            cur_fn = m_sec.group(1)
            meta.setdefault(cur_fn, {})
            cur_attr = None
            in_nv_info = True
            continue

        # cuobjdump --dump-elf emits ".section .nv.info.<fn>" or header lines starting with ELF section name
        if line.startswith(".section") or line.startswith("ELF file"):
            in_nv_info = ".nv.info." in line
            if not in_nv_info:
                cur_fn = None
                cur_attr = None
            continue

        # Fallback format: "Function : <name>" in some cuobjdump versions
        m_fn = _RE_SASS_FUNC.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            meta.setdefault(cur_fn, {})
            cur_attr = None
            in_nv_info = True
            continue

        # Handle compact "EIATTR_REGCOUNT Value: 0x40" or separate lines
        if cur_fn is None and not in_nv_info:
            continue

        m_attr = _RE_ELF_ATTR.search(line)
        if m_attr:
            cur_attr = m_attr.group(1)
            # Some outputs put Value: on the same line
            m_val = _RE_ELF_VAL.search(line)
            if m_val and cur_fn is not None:
                entry = meta[cur_fn]
                val = _parse_int(m_val.group(1))
                if cur_attr == "EIATTR_REGCOUNT":
                    entry["regcount"] = val
                elif cur_attr == "EIATTR_FRAME_SIZE":
                    entry["frame_size"] = max(int(entry.get("frame_size", 0)), val)
                elif cur_attr == "EIATTR_MIN_STACK_SIZE":
                    entry["min_stack_size"] = max(int(entry.get("min_stack_size", 0)), val)
                elif cur_attr == "EIATTR_PARAM_CBANK":
                    entry["param_cbank"] = line
            continue

        if cur_fn is None or cur_attr is None:
            continue

        entry = meta[cur_fn]
        if cur_attr == "EIATTR_REGCOUNT":
            m_val = _RE_ELF_VAL.search(line)
            if m_val:
                entry["regcount"] = _parse_int(m_val.group(1))
                cur_attr = None
        elif cur_attr == "EIATTR_FRAME_SIZE":
            m_val = _RE_ELF_VAL.search(line)
            if m_val:
                entry["frame_size"] = max(int(entry.get("frame_size", 0)), _parse_int(m_val.group(1)))
                cur_attr = None
        elif cur_attr == "EIATTR_MIN_STACK_SIZE":
            m_val = _RE_ELF_VAL.search(line)
            if m_val:
                entry["min_stack_size"] = max(int(entry.get("min_stack_size", 0)), _parse_int(m_val.group(1)))
                cur_attr = None
        elif cur_attr == "EIATTR_PARAM_CBANK":
            if "Value:" in line or "size" in line or "0x" in line:
                entry["param_cbank"] = line
                m_sz = _RE_CBANK_OFFSET.search(line)
                if m_sz:
                    entry["param_cbank_base"] = _parse_int(m_sz.group(1))
                else:
                    nums = _RE_ELF_HEX_WORDS.findall(line)
                    if len(nums) >= 2:
                        # Common format: Value: 0x0 0x3800000 or 0x0 0x380 0x...
                        cand = int(nums[1], 16)
                        if cand in (0x160, 0x380):
                            entry["param_cbank_base"] = cand
                cur_attr = None

    return meta


def parse_elf_reg_fallbacks(elf_text: str, meta: Dict[str, Dict[str, object]]) -> None:
    """Handle cuobjdump --dump-elf-sections/.nv.info alternate formatting (REGCOUNT= / EIATTR_*)."""
    cur_fn: Optional[str] = None
    for raw in elf_text.splitlines():
        line = raw.strip()
        m_sec = re.match(r"^\.nv\.info\.(\S+)", line)
        if m_sec:
            cur_fn = m_sec.group(1)
            meta.setdefault(cur_fn, {})
            continue
        if line.startswith("STT_FUNC") or line.startswith(".text."):
            m_t = re.search(r"\.text\.(\S+)", line)
            if m_t:
                cur_fn = m_t.group(1)
                meta.setdefault(cur_fn, {})
        if cur_fn is None:
            continue
        entry = meta[cur_fn]
        if "EIATTR_FRAME_SIZE" in line:
            m = _RE_ELF_FRAME.search(line)
            if m:
                entry["frame_size"] = max(int(entry.get("frame_size", 0)), int(m.group(1), 16))
        if "EIATTR_MIN_STACK_SIZE" in line:
            m = _RE_ELF_STACK.search(line)
            if m:
                entry["min_stack_size"] = max(int(entry.get("min_stack_size", 0)), int(m.group(1), 16))
        if "REGCOUNT" in line and "regcount" not in entry:
            m = _RE_ELF_REG.search(line)
            if m:
                entry["regcount"] = _parse_int(m.group(1))


def parse_sass(
    sass_text: str,
    elf_meta: Optional[Dict[str, Dict[str, object]]] = None,
    name_filter: Optional[re.Pattern[str]] = None,
) -> List[KernelAudit]:
    """Parse `cuobjdump --dump-sass` text into per-kernel KernelAudit records."""
    audits: List[KernelAudit] = []
    cur_arch = ""
    cur: Optional[KernelAudit] = None
    seen_acqbulk = False
    pending_pc = ""

    def flush() -> None:
        nonlocal cur
        if cur is None:
            return
        if name_filter is None or name_filter.search(cur.name):
            audits.append(cur)
        cur = None

    for raw in sass_text.splitlines():
        m_arch = _RE_SASS_ARCH.search(raw)
        if m_arch and "code for" in raw:
            flush()
            cur_arch = m_arch.group(1)
            continue

        m_fn = _RE_SASS_FUNC.match(raw)
        if m_fn:
            flush()
            fn_name = m_fn.group(1)
            cur = KernelAudit(name=fn_name, arch=cur_arch)
            seen_acqbulk = False
            pending_pc = ""
            if elf_meta and fn_name in elf_meta:
                em = elf_meta[fn_name]
                if "regcount" in em:
                    cur.regcount = int(em["regcount"])  # type: ignore[arg-type]
                if "frame_size" in em:
                    cur.frame_size = int(em["frame_size"])  # type: ignore[arg-type]
                if "min_stack_size" in em:
                    cur.min_stack_size = int(em["min_stack_size"])  # type: ignore[arg-type]
                if "param_cbank" in em:
                    cur.param_cbank = str(em["param_cbank"])
                if "param_cbank_base" in em:
                    cur.param_cbank_base = int(em["param_cbank_base"])  # type: ignore[arg-type]
            # Default param cbank base heuristic when cuobjdump omits exact base field
            if cur.param_cbank_base is None and cur_arch:
                m_sm = re.match(r"sm_(\d+)", cur_arch)
                if m_sm:
                    sm_num = int(m_sm.group(1))
                    if sm_num >= 90:
                        cur.param_cbank_base = 0x380
                    elif sm_num >= 80:
                        cur.param_cbank_base = 0x160
            continue

        if cur is None:
            continue

        stripped = raw.strip()
        if not stripped or stripped.startswith(".") or stripped.startswith("//") or stripped.startswith("{") or stripped.startswith("}"):
            continue

        m_in = _RE_SASS_INSN.match(raw)
        if not m_in:
            continue

        pc = m_in.group(1) or pending_pc
        op = m_in.group(2)
        rest = m_in.group(3) or ""
        pending_pc = ""

        # Skip label lines or header separators like "----"
        if not op or op == "NOP":
            continue

        base_op = op.split(".", 1)[0]

        if base_op == "ACQBULK":
            cur.acqbulk_count += 1
            seen_acqbulk = True
        elif base_op == "PREEXIT":
            cur.preexit_count += 1
        elif base_op == "CALL":
            cur.has_call = True
        elif base_op == "LDL":
            cur.ldl_count += 1
            if pc and len(cur.ldl_pcs) < 8:
                cur.ldl_pcs.append(f"0x{pc}")
        elif base_op == "STL":
            cur.stl_count += 1
            if pc and len(cur.stl_pcs) < 8:
                cur.stl_pcs.append(f"0x{pc}")
        elif base_op == "MEMBAR":
            if ".GL" in op or ".SYS" in op or "GL" in rest:
                cur.membar_gl_count += 1
        elif base_op == "ATOMG":
            cur.atomg_count += 1
            if ".ACQ_REL" in op or ".REL" in op:
                cur.atom_acq_rel_count += 1
        elif base_op == "ATOM":
            if ".ACQ_REL" in op:
                cur.atom_acq_rel_count += 1
        elif base_op == "LDG":
            cur.ldg_total += 1
            if ".CONSTANT" in op:
                cur.ldg_constant_count += 1
                if pc and len(cur.ldg_constant_pcs) < 8:
                    cur.ldg_constant_pcs.append(f"0x{pc}")
            if not seen_acqbulk:
                cur.ldg_before_acqbulk += 1
                if pc and len(cur.ldg_before_acqbulk_pcs) < 8:
                    cur.ldg_before_acqbulk_pcs.append(f"0x{pc}")

    flush()
    return audits


def _run_cuobjdump(flag: str, target: str) -> str:
    res = subprocess.run(
        ["cuobjdump", flag, target],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"cuobjdump {flag} {target} failed (rc={res.returncode}): {res.stderr.strip()}")
    return res.stdout


def audit_target(target: str, name_filter: Optional[re.Pattern[str]] = None) -> List[KernelAudit]:
    elf_text = _run_cuobjdump("--dump-elf", target)
    sass_text = _run_cuobjdump("--dump-sass", target)
    elf_meta = parse_elf_metadata(elf_text)
    parse_elf_reg_fallbacks(elf_text, elf_meta)
    return parse_sass(sass_text, elf_meta=elf_meta, name_filter=name_filter)


def short_name(mangled: str, max_len: int = 72) -> str:
    s = mangled
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def summarize(audits: List[KernelAudit]) -> Dict[str, object]:
    return {
        "total_kernels": len(audits),
        "pdl_kernels": sum(1 for k in audits if k.acqbulk_count > 0),
        "spill_failures": sum(1 for k in audits if k.status == "FAIL_SPILL"),
        "abi_frame_warnings": sum(1 for k in audits if k.abi_frame_only),
        "pdl_constant_warnings": sum(1 for k in audits if k.acqbulk_count > 0 and k.ldg_constant_count > 0),
        "total_ldl": sum(k.ldl_count for k in audits),
        "total_stl": sum(k.stl_count for k in audits),
        "total_ldg_constant_in_pdl": sum(k.ldg_constant_count for k in audits if k.acqbulk_count > 0),
        "total_ldg_before_acqbulk": sum(k.ldg_before_acqbulk for k in audits if k.acqbulk_count > 0),
        "total_membar_gl": sum(k.membar_gl_count for k in audits),
        "total_atom_acq_rel": sum(k.atom_acq_rel_count for k in audits),
    }


def format_report(audits: List[KernelAudit], baseline: Optional[Dict[str, dict]] = None) -> str:
    lines: List[str] = []
    hdr = (
        f"{'STATUS':14s} {'ARCH':8s} {'REG':>4s} {'FRM':>4s} {'LDL/STL':>7s} "
        f"{'ACQ':>3s} {'PRE':>3s} {'PRE_LDG':>7s} {'CST_LDG':>7s} {'MEMB':>4s} {'AR_AT':>5s}  KERNEL"
    )
    lines.append(hdr)
    lines.append("-" * (len(hdr) + 16))
    for k in audits:
        reg_s = str(k.regcount) if k.regcount is not None else "-"
        delta = ""
        if baseline is not None and k.name in baseline:
            b = baseline[k.name]
            parts = []
            if k.ldg_constant_count != b.get("ldg_constant_count", 0):
                parts.append(f"cst:{b.get('ldg_constant_count',0)}->{k.ldg_constant_count}")
            if k.membar_gl_count != b.get("membar_gl_count", 0):
                parts.append(f"mb:{b.get('membar_gl_count',0)}->{k.membar_gl_count}")
            if k.atom_acq_rel_count != b.get("atom_acq_rel_count", 0):
                parts.append(f"at:{b.get('atom_acq_rel_count',0)}->{k.atom_acq_rel_count}")
            if k.ldl_count != b.get("ldl_count", 0) or k.stl_count != b.get("stl_count", 0):
                parts.append(f"sp:{b.get('ldl_count',0)}/{b.get('stl_count',0)}->{k.ldl_count}/{k.stl_count}")
            if parts:
                delta = f"  [{', '.join(parts)}]"
        lines.append(
            f"{k.status:14s} {k.arch:8s} {reg_s:>4s} {k.frame_size:>4d} "
            f"{k.ldl_count:>3d}/{k.stl_count:<3d} {k.acqbulk_count:>3d} {k.preexit_count:>3d} "
            f"{(k.ldg_before_acqbulk if k.acqbulk_count > 0 else 0):>7d} {k.ldg_constant_count:>7d} "
            f"{k.membar_gl_count:>4d} {k.atom_acq_rel_count:>5d}  {short_name(k.name)}{delta}"
        )
    s = summarize(audits)
    lines.append("")
    lines.append(
        f"SUMMARY: kernels={s['total_kernels']} pdl={s['pdl_kernels']} "
        f"fail_spill={s['spill_failures']} abi_frame={s['abi_frame_warnings']} "
        f"pdl_const_warn={s['pdl_constant_warnings']} ldl={s['total_ldl']} stl={s['total_stl']} "
        f"pdl_cst_ldg={s['total_ldg_constant_in_pdl']} pre_acq_ldg={s['total_ldg_before_acqbulk']} "
        f"membar_gl={s['total_membar_gl']} atom_acq_rel={s['total_atom_acq_rel']}"
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Static SASS + ELF register-spill and PDL audit")
    ap.add_argument("targets", nargs="+", help="CUDA object files (.o) or linked binaries")
    ap.add_argument("--filter", default=None, help="Regex filter for kernel names")
    ap.add_argument("--json", dest="json_out", default=None, help="Write JSON report to path")
    ap.add_argument("--baseline", default=None, help="Baseline JSON report for delta display")
    ap.add_argument("--fail-on-spill", action="store_true", help="Exit nonzero on FAIL_SPILL kernels")
    ap.add_argument("--fail-on-pdl-const", action="store_true", help="Exit nonzero on WARN_PDL_CONST kernels")
    ap.add_argument("--only-issues", action="store_true", help="Show only non-PASS kernels or baseline deltas")
    args = ap.parse_args(argv)

    pat = re.compile(args.filter) if args.filter else None
    all_audits: List[KernelAudit] = []
    for t in args.targets:
        if not Path(t).exists():
            print(f"ERROR: target not found: {t}", file=sys.stderr)
            return 2
        all_audits.extend(audit_target(t, name_filter=pat))

    baseline_map: Optional[Dict[str, dict]] = None
    if args.baseline:
        bdata = json.loads(Path(args.baseline).read_text())
        baseline_map = {k["name"]: k for k in bdata.get("kernels", [])}

    summary = summarize(all_audits)
    if args.json_out:
        payload = {
            "targets": args.targets,
            "summary": summary,
            "kernels": [
                {**asdict(k), "status": k.status, "abi_frame_only": k.abi_frame_only}
                for k in all_audits
            ],
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n")

    shown = all_audits
    if args.only_issues:
        shown = []
        for k in all_audits:
            changed = False
            if baseline_map is not None and k.name in baseline_map:
                b = baseline_map[k.name]
                changed = (
                    k.ldg_constant_count != b.get("ldg_constant_count", 0)
                    or k.membar_gl_count != b.get("membar_gl_count", 0)
                    or k.atom_acq_rel_count != b.get("atom_acq_rel_count", 0)
                    or k.ldl_count != b.get("ldl_count", 0)
                    or k.stl_count != b.get("stl_count", 0)
                )
            if k.status != "PASS" or changed:
                shown.append(k)

    print(format_report(shown, baseline=baseline_map))

    if args.fail_on_spill and summary["spill_failures"] > 0:  # type: ignore[operator]
        return 1
    if args.fail_on_pdl_const and summary["pdl_constant_warnings"] > 0:  # type: ignore[operator]
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
