from pathlib import Path
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class TestForecast(unittest.TestCase):
    def test_years(self):
        app = AppTest.from_file(str(ROOT/"app/app.py"), default_timeout=30).run()
        forecast = pd.read_csv(ROOT/"report/forecast.csv").set_index("date")
        for year in (2027, 2028, 2029):
            app.selectbox[2].select(year)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            base, price = [int(m.value.split()[0].replace(".", "")) for m in app.metric]
            factor = forecast.loc[str(year)+"Q4","factor"]
            self.assertAlmostEqual(base*factor, price, delta=5)
