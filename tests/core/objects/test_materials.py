import unittest

from core.generate.errors import ConfigError
from core.objects.materials import MATERIALS, Material, get_material

REQUIRED = ("pla", "abs", "wood", "ceramic", "glass", "steel", "aluminium", "rubber", "foam", "cardboard")


class MaterialTests(unittest.TestCase):
    def test_required_materials_present(self):
        for name in REQUIRED:
            self.assertIn(name, MATERIALS)

    def test_values_are_physical(self):
        for name, mat in MATERIALS.items():
            self.assertIsInstance(mat, Material)
            self.assertGreater(mat.density_kg_m3, 0, name)
            self.assertGreater(mat.static_friction, 0, name)
            self.assertGreaterEqual(mat.static_friction, mat.dynamic_friction, name)
            self.assertTrue(0.0 <= mat.restitution <= 1.0, name)

    def test_known_densities(self):
        self.assertEqual(get_material("steel").density_kg_m3, 7850.0)
        self.assertEqual(get_material("pla").density_kg_m3, 1240.0)

    def test_unknown_material_lists_names(self):
        with self.assertRaises(ConfigError) as ctx:
            get_material("unobtainium")
        self.assertIn("unobtainium", str(ctx.exception))
        self.assertIn("ceramic", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
