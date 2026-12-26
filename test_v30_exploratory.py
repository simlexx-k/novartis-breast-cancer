"""Tests of the separate packaging path; real data unavailable here."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import v30_exploratory as x


class V30ExploratoryTests(unittest.TestCase):
    def test_gate(self):
        d=dict(protocol=x.v30.PROTOCOL,mode="smoke",folds=2,promote=False,
            gain=dict(original=.000723,repeat=.001062),wins=dict(original=1,repeat=1))
        x.check_smoke(d)
        for name,value in (("folds",30),("promote",True),("mode","full"),
                          ("gain",dict(original=.001,repeat=-.001)),
                          ("wins",dict(original=1,repeat=0))):
            with self.assertRaises(ValueError):
                x.check_smoke(dict(d,**{name:value}))

    def test_acknowledgment_precedes_inputs(self):
        with patch.object(x.v30,"load",side_effect=AssertionError("Read inputs")):
            with self.assertRaisesRegex(ValueError,"acknowledge"):
                x.build(SimpleNamespace(acknowledge_smoke_only=False))

    def test_metadata(self):
        d=x.metadata("simonkosgei")
        self.assertEqual(d["id"],"simonkosgei/novartis-v30-exploratory")
        self.assertEqual(d["title"].lower().replace(" ","-"),x.KERNEL_SLUG)
        self.assertEqual(d["code_file"],x.BOOK_NAME)
        self.assertEqual(d["dataset_sources"],["leoprovorov/survivalpfn-v01-offline"])
        self.assertEqual(d["competition_sources"],["novartis-breastcancer"])
        self.assertEqual(d["enable_internet"],"false")
        self.assertEqual(d["enable_gpu"],"false")

    def test_executable_cells_unchanged(self):
        b={"cells":[{"cell_type":"markdown","source":["V30"]},
                    {"cell_type":"code","source":["print('test')"]}]}
        old=copy.deepcopy(b)
        self.assertEqual(x.code(x.mark_exploratory(b)),x.code(old))
        self.assertIn("Exploratory submission","".join(b["cells"][0]["source"]))


if __name__=="__main__":
    unittest.main()
