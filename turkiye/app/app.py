from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="İstanbul | Konut tahmini", page_icon="🏡")


@st.cache_resource
def load(stamp):
    return joblib.load(ROOT/"models/best_model.joblib")


def tl(value):
    return f"{value:,.0f} TL".replace(",", ".")


model = load((ROOT/"models/best_model.joblib").stat().st_mtime_ns)
results = pd.read_csv(ROOT/"report/results.csv")
forecast = pd.read_csv(ROOT/"report/forecast.csv")
categories = model.regressor_["prep"].named_transformers_["cat"][-1].categories_
st.caption("İSTANBUL   /   KONUT PİYASASI     •     2027 — 2029")
st.title("Evin gelecekteki ilan fiyatı")
st.write("Mart 2026 ilanlarından hareketle seçtiğiniz yılın son çeyreği için nominal TL senaryosu.")
tab, comparison = st.tabs(["Tahmin", "Model karşılaştırması"])
with tab:
    a,b,c = st.columns(3)
    district = a.selectbox("İlçe", categories[0])
    prefix = district + " / "
    neighborhood = b.selectbox("Mahalle", [n[len(prefix):] for n in categories[1] if n.startswith(prefix)])
    year = c.selectbox("Hedef yıl", [2027, 2028, 2029])
    a,b,c = st.columns(3)
    row = dict(net_sqm=a.number_input("Net alan (m²)",20,350,100),
               rooms=b.number_input("Oda",1,8,3), halls=c.number_input("Salon",0,2,1),
               building_age=a.number_input("Bina yaşı (Mart 2026)",0,100,10),
               bathroom_count=b.number_input("Banyo",1,6,1),
               is_in_complex=int(c.checkbox("Site içinde")),
               district=district, neighborhood=prefix+neighborhood)
    if st.button("Fiyatı tahmin et", type="primary",width="stretch"):
        price = model.predict(pd.DataFrame([row])[model.feature_names_in_])[0]
        selected = forecast[forecast.date == f"{year}Q4"].iloc[0]
        a,b = st.columns(2)
        a.metric("Mart 2026 • Baz tahmin",tl(price))
        b.metric(f"{year} • Son çeyrek",tl(price*selected.factor))
        st.warning(f"Bu vadede geçmiş endeks tahminlerinin ortalama mutlak yüzde hatası %{selected.mape:.1f}. "
                   "Bu oran tek evin hata sınırını göstermez. Özellikle uzak yıllar yüksek belirsizlik taşır.")
        curve = forecast[forecast.h <= selected.h].set_index("date").factor * price
        st.line_chart(curve, y_label="Nominal TL", x_label="Çeyrek",height=220)
    st.caption("İstanbul ilanlarının Türkiye endeksiyle aynı oranda değiştiği varsayılır. "
               "Gerçek satış fiyatı veya yatırım tavsiyesi değildir.")
with comparison:
    st.subheader("Mart 2026 ilanları")
    st.write("Seçilen model",results.iloc[0].Model)
    st.dataframe(results.round(3),hide_index=True)
    st.image(str(ROOT/"report/figures/model.png"))
    st.subheader("Türkiye endeksi • geçmiş dönem testi")
    st.write("Son 12 hedef çeyrekte ortalama mutlak yüzde hata. Düşük değer daha iyi.")
    st.dataframe(forecast.iloc[[5,9,13],[0,3,4]].rename(columns={
        "date":"Hedef","mape":"Ridge (%)","flat_mape":"Sabit endeks (%)"}).round(2),hide_index=True)
