import os
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Traffic Monitoring", page_icon="🚦", layout="wide")
DATA = "data"
DEFAULT_LIMIT = 80

st.title("🚦 Smart Traffic Monitoring & Speed Violation Detection")
st.caption("YOLO detection, ByteTrack tracking, speed estimation, plate detection and OCR")

# All videos if available, otherwise video 1 only
csv = f"{DATA}/all_results.csv" if os.path.exists(f"{DATA}/all_results.csv") else f"{DATA}/final_results.csv"
df = pd.read_csv(csv)
if "speed_limit" not in df:
    df["speed_limit"] = DEFAULT_LIMIT
df["speed_limit"] = df.speed_limit.fillna(DEFAULT_LIMIT)

video = st.sidebar.selectbox("Video", ["All videos"] + sorted(df.video.unique()))
if video != "All videos":
    df = df[df.video == video]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Vehicles", len(df))
c2.metric("Violations", int(df.violation.sum()))
c3.metric("Average speed", f"{df.speed_kmh.mean():.0f} km/h" if df.speed_kmh.notna().any() else "-")
c4.metric("Plates read", int(df.plate.notna().sum()))

if os.path.exists(f"{DATA}/final_video.mp4"):
    st.video(f"{DATA}/final_video.mp4")

tab_all, tab_viol, tab_search, tab_charts = st.tabs(["All vehicles", "Violations", "Search plate", "Charts"])

with tab_all:
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "traffic_results.csv")

with tab_viol:
    viol = df[df.violation].sort_values("speed_kmh", ascending=False)
    st.write(f"{len(viol)} vehicles above the speed limit of their video (+5% tolerance)")
    for r in viol.itertuples():
        col_img, col_txt = st.columns([1, 3])
        snap = f"{DATA}/violations/{Path(str(r.video)).stem}_{r.track_id}.jpg"
        if os.path.exists(snap):
            col_img.image(snap)
        col_txt.markdown(f"**{r.video} | Track #{r.track_id}** ({r.vehicle_type})  \n"
                         f"Speed: **{r.speed_kmh:.0f} km/h** (limit {r.speed_limit:.0f} km/h)  \n"
                         f"Plate: **{r.plate if pd.notna(r.plate) else 'not readable'}**")

with tab_search:
    q = st.text_input("Plate number (full or part)").upper().replace(" ", "")
    if q:
        hits = df[df.plate.fillna("").str.contains(q)]
        if len(hits):
            st.dataframe(hits, width="stretch", hide_index=True)
        else:
            st.warning("No vehicle found")

with tab_charts:
    st.subheader("Vehicle types")
    st.bar_chart(df.vehicle_type.value_counts())
    st.subheader("Speeds (km/h)")
    sp = df.dropna(subset=["speed_kmh"])
    st.bar_chart(pd.Series(sp.speed_kmh.values, index=sp.video.astype(str) + " #" + sp.track_id.astype(str)))
