"""FactoryPulse dashboard. Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from factorypulse.agent import ask  # noqa: E402
from factorypulse.config import REPORTS, WAREHOUSE  # noqa: E402
from factorypulse.service import fleet_top_risk, predict_machine  # noqa: E402

st.set_page_config(page_title="FactoryPulse", layout="wide")
st.title("FactoryPulse: predictive maintenance copilot")
st.caption("Microsoft Azure PdM dataset (simulated, 100 machines, 2015). Model trained Jan-Aug, tested Oct-Dec.")

as_of = st.sidebar.text_input("As of (test period)", "2015-11-15 23:59:59")
tab_fleet, tab_machine, tab_chat, tab_model = st.tabs(["Fleet risk", "Machine detail", "Copilot chat", "Model card"])

with tab_fleet:
    top = pd.DataFrame(fleet_top_risk(as_of, 15))
    c1, c2 = st.columns(2)
    c1.metric("Machines on alert", int(top.alert.sum()))
    c2.metric("Highest risk", f"{top.failure_prob_24h.max():.0%}")
    st.dataframe(top, width="stretch", hide_index=True)

with tab_machine:
    mid = st.number_input("Machine ID", 1, 100, 23)
    p = predict_machine(int(mid), as_of)
    a, b, c = st.columns(3)
    a.metric("24 h failure probability", f"{p['failure_prob_24h']:.1%}")
    b.metric("Alert", "YES" if p["alert"] else "no")
    c.metric("Likely component", p["likely_component"])
    st.subheader("Why? (SHAP drivers)")
    d = pd.DataFrame(p["top_drivers"]).set_index("feature")
    st.bar_chart(d["shap"])
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    hist = con.execute("SELECT date_key, volt_mean, rotate_mean, pressure_mean, vibration_mean "
                       "FROM fact_telemetry_daily WHERE machine_id = ? AND date_key <= CAST(? AS DATE) "
                       "ORDER BY date_key DESC LIMIT 60", [int(mid), as_of]).df()
    con.close()
    st.subheader("Last 60 days of sensor means")
    st.line_chart(hist.set_index("date_key").sort_index())

with tab_chat:
    st.write("Ask about risk, failures, procedures, or say *create a work order for machine 23 on 2015-11-15*.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, text in st.session_state.chat:
        st.chat_message(role).write(text)
    if q := st.chat_input("Your question"):
        st.session_state.chat.append(("user", q))
        r = ask(q)
        reply = r["answer"] + (f"\n\n_tools: {', '.join(r['tools_used'])} | mode: {r['mode']}_" if r["tools_used"] else "")
        st.session_state.chat.append(("assistant", reply))
        st.rerun()

with tab_model:
    m = json.loads((REPORTS / "metrics.json").read_text())
    st.json({"best_model": m["best_model"], "test": m["test"][m["best_model"]]})
    if (REPORTS / "experiments.json").exists():
        st.subheader("Robustness experiments")
        st.json(json.loads((REPORTS / "experiments.json").read_text()))
    if (REPORTS / "shap_top_features.png").exists():
        st.image(str(REPORTS / "shap_top_features.png"))
