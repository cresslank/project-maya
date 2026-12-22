#!/usr/bin/env python3
"""Unit tests for tools/ds4/pdl_sass_audit.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "ds4"))
import pdl_sass_audit as audit  # noqa: E402


SYNTHETIC_ELF = """
.nv.info.k_clean
  Attribute: EIATTR_REGCOUNT
  Value: 0x40
  Attribute: EIATTR_FRAME_SIZE
  Value: 0x0
  Attribute: EIATTR_MIN_STACK_SIZE
  Value: 0x0
  Attribute: EIATTR_PARAM_CBANK
  Value: 0x0 0x380

.nv.info.k_spill
  Attribute: EIATTR_REGCOUNT
  Value: 0x80
  Attribute: EIATTR_FRAME_SIZE
  Value: 0x20
  Attribute: EIATTR_MIN_STACK_SIZE
  Value: 0x20

.nv.info.k_abi_only
  Attribute: EIATTR_REGCOUNT
  Value: 0x50
  Attribute: EIATTR_FRAME_SIZE
  Value: 0x10

.nv.info.k_pdl_const
  Attribute: EIATTR_REGCOUNT
  Value: 0x60
  Attribute: EIATTR_FRAME_SIZE
  Value: 0x0
"""

SYNTHETIC_SASS = """
code for sm_120a
  Function : k_clean
    /*0000*/ LDG.E R2, [R4] ;
    /*0010*/ ACQBULK ;
    /*0020*/ LDG.E.128 R4, [R6] ;
    /*0030*/ PREEXIT ;
    /*0040*/ EXIT ;

  Function : k_spill
    /*0000*/ STL [R1+0x8], R4 ;
    /*0010*/ LDL R4, [R1+0x8] ;
    /*0020*/ EXIT ;

  Function : k_abi_only
    /*0000*/ CALL.ABS.NOINC 0x100 ;
    /*0010*/ EXIT ;

  Function : k_pdl_const
    /*0000*/ ACQBULK ;
    /*0010*/ LDG.E.CONSTANT.128 R4, [R6] ;
    /*0020*/ ATOMG.E.ADD.U32.ACQ_REL.GPU R8, [R10], R12 ;
    /*0030*/ PREEXIT ;
    /*0040*/ EXIT ;
"""


class PdlSassAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = audit.parse_elf_metadata(SYNTHETIC_ELF)
        audit.parse_elf_reg_fallbacks(SYNTHETIC_ELF, self.meta)
        self.results = {k.name: k for k in audit.parse_sass(SYNTHETIC_SASS, elf_meta=self.meta)}

    def test_clean_pdl_kernel(self) -> None:
        k = self.results["k_clean"]
        self.assertEqual(k.status, "PASS")
        self.assertEqual(k.arch, "sm_120a")
        self.assertEqual(k.regcount, 64)
        self.assertEqual(k.param_cbank_base, 0x380)
        self.assertEqual(k.acqbulk_count, 1)
        self.assertEqual(k.preexit_count, 1)
        self.assertEqual(k.ldg_before_acqbulk, 1)
        self.assertEqual(k.ldg_constant_count, 0)
        self.assertEqual(k.ldl_count, 0)
        self.assertEqual(k.stl_count, 0)

    def test_spill_detected(self) -> None:
        k = self.results["k_spill"]
        self.assertEqual(k.status, "FAIL_SPILL")
        self.assertEqual(k.frame_size, 32)
        self.assertEqual(k.ldl_count, 1)
        self.assertEqual(k.stl_count, 1)
        self.assertEqual(k.ldl_pcs, ["0x0010"])
        self.assertEqual(k.stl_pcs, ["0x0000"])

    def test_abi_frame_distinguished_from_spill(self) -> None:
        k = self.results["k_abi_only"]
        self.assertTrue(k.has_call)
        self.assertTrue(k.abi_frame_only)
        self.assertFalse(k.has_spill)
        self.assertEqual(k.status, "WARN_ABI_FRAME")

    def test_pdl_constant_and_atom_acq_rel_detected(self) -> None:
        k = self.results["k_pdl_const"]
        self.assertEqual(k.status, "WARN_PDL_CONST")
        self.assertEqual(k.ldg_constant_count, 1)
        self.assertEqual(k.ldg_constant_pcs, ["0x0010"])
        self.assertEqual(k.atomg_count, 1)
        self.assertEqual(k.atom_acq_rel_count, 1)

    def test_summary_counts(self) -> None:
        s = audit.summarize(list(self.results.values()))
        self.assertEqual(s["total_kernels"], 4)
        self.assertEqual(s["pdl_kernels"], 2)
        self.assertEqual(s["spill_failures"], 1)
        self.assertEqual(s["abi_frame_warnings"], 1)
        self.assertEqual(s["pdl_constant_warnings"], 1)
        self.assertEqual(s["total_atom_acq_rel"], 1)


if __name__ == "__main__":
    unittest.main()
