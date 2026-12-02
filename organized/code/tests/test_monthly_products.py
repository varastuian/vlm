from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rasterio

import monthly_products as monthly


class MonthlyProductTests(unittest.TestCase):
    def test_resume_keeps_provenance_and_uses_cached_optical_date(self):
        when = datetime(2020, 7, 12, tzinfo=timezone.utc)
        when_radar = datetime(2020, 7, 13, tzinfo=timezone.utc)
        optical = SimpleNamespace(id='original-optical', datetime=when, properties={'eo:cloud_cover': 2})
        radar = SimpleNamespace(id='original-radar', datetime=when_radar, properties={'sat:relative_orbit': 137})

        def find(_catalog, collection, *_params, reference):
            if collection == 'sentinel-2-l2a':
                return optical
            self.assertEqual(reference, when)
            return radar

        def export(item, bands, path, grid, *, is_sar):
            with rasterio.open(path, 'w', driver='GTiff', crs=monthly.CRS, count=len(bands),
                               dtype='uint16', **grid) as raster:
                raster.write(np.ones((len(bands), grid['height'], grid['width']), dtype='uint16'))
                raster.descriptions = tuple(b.upper() for b in bands)
                raster.update_tags(**monthly.raster_tags(item))

        with TemporaryDirectory() as temp:
            def download(resolution=20):
                return monthly.download_time_series(2020, 2020, 'yearly', 2, resolution,
                                                    30, 'Any', list(monthly.SENSORS), temp)

            with patch.object(monthly, 'open_catalog'), patch.object(monthly, 'find_best_scene', side_effect=find), \
                 patch.object(monthly, 'recorded_scene', return_value=radar) as recorded, \
                 patch.object(monthly, 'sign_scene', side_effect=lambda item: item), \
                 patch.object(monthly, 'export_scene', side_effect=export):
                folder, first = download()
                (folder / first[1]['file']).unlink()
                _, resumed = download()
                self.assertEqual([r['status'] for r in resumed], ['already_exists', 'downloaded'])
                self.assertEqual(recorded.call_args.args[1:], ('sentinel-1-rtc', radar.id))
            with patch.object(monthly, 'open_catalog', side_effect=AssertionError('unexpected network lookup')):
                _, cached = download()
                self.assertEqual([r['scene_id'] for r in cached], [optical.id, radar.id])
                self.assertEqual([r['status'] for r in cached], ['already_exists', 'already_exists'])
                self.assertEqual(cached[0]['cloud_percent_scene'], '2')
                manifest = Path(temp) / 'manifest.csv'
                before = manifest.read_bytes()
                with self.assertRaisesRegex(ValueError, 'different settings'):
                    download(10)
                self.assertEqual(manifest.read_bytes(), before)
                with rasterio.open(folder / cached[0]['file'], 'r+') as raster:
                    raster.update_tags(scene_id='unrelated-scene')
                _, rejected = download()
                self.assertEqual(rejected[0]['status'], 'error')
                self.assertEqual(rejected[0]['scene_id'], optical.id)
                self.assertIn('manifest disagree', rejected[0]['error'])
