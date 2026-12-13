import unittest
from audit_olist_geospatial_feasibility_v3 import zip_prefix, valid_coord, brazil_bounds, haversine_km, dist_bin, safe_quantiles

class GeospatialAuditTests(unittest.TestCase):
    def test_zip_leading_zero(self):
        self.assertEqual(zip_prefix('1234'), '01234')
    def test_zip_existing_five(self):
        self.assertEqual(zip_prefix('00123'), '00123')
    def test_invalid_zips(self):
        for x in ('', '12A4', '123456'):
            self.assertIsNone(zip_prefix(x))
    def test_valid_coord(self):
        self.assertEqual(valid_coord('-23.5', '-46.6'),(-23.5,-46.6))
    def test_invalid_coord(self):
        for x in ('nan', '200', 'x'):
            self.assertIsNone(valid_coord(x,'-46.6'))
    def test_brazil_bounds(self):
        self.assertTrue(brazil_bounds((-23.5,-46.6)))
        self.assertFalse(brazil_bounds((20,-46.6)))
    def test_distance_same_point(self):
        self.assertAlmostEqual(haversine_km((-23,-46),(-23,-46)),0)
    def test_distance_symmetry(self):
        a=(-23.5,-46.6);b=(-22.9,-43.2)
        self.assertAlmostEqual(haversine_km(a,b),haversine_km(b,a))
        self.assertTrue(haversine_km(a,b)>100)
    def test_distance_bands(self):
        self.assertEqual(dist_bin(100),'100-300 km')
        self.assertEqual(dist_bin(3000),'3000+ km')
    def test_quantiles_empty(self):
        self.assertIsNone(safe_quantiles([])['median'])
    def test_quantiles_single(self):
        self.assertEqual(safe_quantiles([5])['max'],5)

if __name__=='__main__':unittest.main()
