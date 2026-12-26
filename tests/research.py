"""Small regression checks for offline incident and paired-study scoring."""
import hashlib
import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from independent import drives, metrics
from unified_report import parse


class EvidenceTests(unittest.TestCase):
    def test_snapshot_uses_prior_counts_and_separate_serials(self):
        # Find two small anonymous fixture IDs in different split partitions.
        def serial(bit):
            return next(str(i) for i in range(100)
                        if hashlib.sha256(str(i).encode()).digest()[0] % 2 == bit)

        train, test = serial(0), serial(1)
        with zipfile.ZipFile(io.BytesIO(), 'w') as archive:
            for day in range(30, 32):
                self.snapshot(archive, f'2013-08-{day}', train, test, 0)
            self.snapshot(archive, '2013-09-01', train, test, 1)
            self.snapshot(archive, '2013-09-03', train, test, 0)
            report = drives([(2013, archive)])['2013']
        self.assertEqual(report['eligible_drive_days'], 1)
        self.assertEqual(report['bins'][0]['fit_days'], 1)
        self.assertEqual(report['bins'][0]['test_failures'], 1)
        self.assertEqual(report['bins'][3]['test_days'], 0)
        self.assertEqual(report['exclusions']['test_no_eligible_history'], 1)
        self.assertFalse(report['enough_incidents'])

    @staticmethod
    def snapshot(archive, date, train, test, fail):
        text = 'date,serial_number,model,capacity_bytes,failure,smart_5_raw,smart_197_raw\n'
        text += f'{date},{train},A,100,0,0,0\n{date},{test},B,100,{fail},{fail},{fail}\n'
        archive.writestr('2013/'+date+'.csv', text)

    def test_brier_aggregates_positive_and_negative_days(self):
        row = metrics([2,1,1,0,0,0,0,0],[.25,.5,.2,.3],.4)
        self.assertAlmostEqual(row['brier'], (.25**2+.75**2+.5**2)/3)
        self.assertAlmostEqual(row['calibration_error'], 1/3)

    def test_empty_panel_is_not_evidence(self):
        with self.assertRaisesRegex(ValueError,'families'):
            parse([],range(512),{'unified'})


if __name__=='__main__':
    unittest.main()
