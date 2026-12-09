"""Streamlit dashboard for the Smart Vehicle Monitoring System. It only talks to the API.

    streamlit run dashboard/app.py          (API_URL defaults to http://localhost:8000)
"""

import base64
import os
from datetime import date, datetime, time, timedelta

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ENTRY, EXIT = "#257de0", "#f47230"  # categorical slots 1 and 2; validated as an adjacent pair
CRITICAL = "#d03b3b"

st.set_page_config(page_title="Vehicle Monitoring", page_icon="🚗", layout="wide")


# ---- API access --------------------------------------------------------------------------------


class ApiError(Exception):
    pass


def call(method: str, path: str, **kwargs):
    headers = {"Authorization": f"Bearer {st.session_state.token}"} if st.session_state.get("token") else {}
    try:
        response = requests.request(method, API + path, headers=headers, timeout=10, **kwargs)
    except requests.RequestException:
        raise ApiError(f"The API at {API} is not reachable. Is `docker compose up` running?") from None
    if response.status_code == 401 and st.session_state.get("token"):
        st.session_state.clear()  # the token expired: log in again
        st.rerun()
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise ApiError(f"{response.status_code}: {detail}")
    return response


def get(path: str, **params):
    return call("GET", path, params={k: v for k, v in params.items() if v not in (None, "")}).json()


@st.cache_data(ttl=600, show_spinner=False)
def image_uri(path: str | None, token: str) -> str | None:
    """Snapshots need the token, so the browser cannot load them directly: embed them as data URIs."""
    if not path:
        return None
    response = requests.get(f"{API}/snapshots/{path}", headers={"Authorization": f"Bearer {token}"}, timeout=10)
    if response.status_code != 200:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(response.content).decode()


def image(path: str | None) -> str | None:
    return image_uri(path, st.session_state.token)


def is_admin() -> bool:
    return st.session_state.get("role") == "admin"


def plate_label(plate: str | None) -> str:
    return plate or "— unread —"


# ---- pages -------------------------------------------------------------------------------------


def login_page() -> None:
    st.title("Smart Vehicle Monitoring")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            try:
                response = requests.post(f"{API}/auth/token", data={"username": username, "password": password}, timeout=10)
            except requests.RequestException:
                st.error(f"The API at {API} is not reachable.")
                return
            if response.status_code != 200:
                st.error("Wrong username or password.")
                return
            st.session_state.token = response.json()["access_token"]
            st.session_state.role = response.json()["role"]
            st.session_state.username = username
            st.rerun()
    st.caption("Accounts: admin (corrects plates, edits the watchlist) and viewer (read only). Passwords are in .env.")


def events_table(items: list[dict], key: str) -> None:
    if not items:
        st.info("No events.")
        return
    rows = pd.DataFrame([{
        "id": e["id"],
        "time": datetime.fromisoformat(e["event_time"]),
        "direction": e["direction"],
        "plate": plate_label(e["plate"]),
        "alert": ("⚠ watchlist" if e["watchlist_hit"] else "") + (" review" if e["needs_review"] else ""),
        "plate image": image(e["plate_img"]),
        "vehicle": image(e["vehicle_img"]),
        "confidence": e["confidence"],
        "type": e["vehicle_type"],
        "camera": e["camera_id"],
        "watchlist reason": e["watchlist_reason"] or "",
    } for e in items])
    st.dataframe(
        rows.style.apply(lambda r: [f"color: {CRITICAL}; font-weight: 600" if r["watchlist reason"] else ""] * len(r), axis=1),
        key=key,
        hide_index=True,
        width="stretch",
        row_height=56,
        height=38 + 57 * len(rows),
        column_config={
            "time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
            "plate image": st.column_config.ImageColumn(width="medium"),
            "vehicle": st.column_config.ImageColumn(width="small"),
            "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )


def live_page() -> None:
    st.header("Live")
    cameras = get("/cameras") or ["archive_gate"]
    camera = st.selectbox("Camera", cameras, index=cameras.index("archive_gate") if "archive_gate" in cameras else 0)

    @st.fragment(run_every=timedelta(seconds=2))
    def refresh() -> None:
        frame_column, events_column = st.columns([3, 2])
        with frame_column:
            response = requests.get(f"{API}/live/frame/{camera}", timeout=5,
                                    headers={"Authorization": f"Bearer {st.session_state.token}"})
            if response.status_code == 200:
                taken = datetime.fromisoformat(response.headers.get("X-Frame-Time", datetime.now().isoformat()))
                age = (datetime.now() - taken).total_seconds()
                st.image(response.content, width="stretch")
                st.caption(f"{'Last frame' if age > 10 else 'Updating'} · {taken:%H:%M:%S}")
            else:
                st.info("No frame yet. Start the pipeline: `python -m pipeline.run --camera " + camera + "`")
        with events_column:
            st.subheader("Latest events")
            for event in get("/events", camera=camera, limit=8)["items"]:
                when = datetime.fromisoformat(event["event_time"])
                arrow = "⬇ ENTRY" if event["direction"] == "ENTRY" else "⬆ EXIT"
                with st.container(border=True):
                    left, right = st.columns([2, 3])
                    if event["plate_img"]:
                        left.image(image(event["plate_img"]), width="stretch")
                    alert = f"  \n:red[**⚠ Watchlist: {event['watchlist_reason']}**]" if event["watchlist_hit"] else ""
                    review = "  \n:orange[needs review]" if event["needs_review"] else ""
                    right.markdown(f"**{plate_label(event['plate'])}**  \n{arrow} · {when:%H:%M:%S} · "
                                   f"{event['vehicle_type'] or ''}{review}{alert}")

    refresh()


def events_page() -> None:
    st.header("Events")
    filters = st.columns([2, 2, 1, 1])
    plate = filters[0].text_input("Plate contains", placeholder="e.g. MH02")
    days = filters[1].date_input("Dates", (date.today() - timedelta(days=7), date.today()))
    everything = {"format_func": lambda v: v or "all"}
    direction = filters[2].selectbox("Direction", ["", "ENTRY", "EXIT"], **everything)
    camera = filters[3].selectbox("Camera", [""] + get("/cameras"), **everything)
    start, end = (days + (days[0],))[:2] if isinstance(days, tuple) and days else (None, None)
    size = 25
    page = st.session_state.get("events_page", 0)
    result = get("/events", plate=plate, direction=direction, camera=camera, limit=size, offset=page * size,
                 start=datetime.combine(start, time()).isoformat() if start else None,
                 end=datetime.combine(end, time.max).isoformat() if end else None)
    st.caption(f"{result['total']} events")
    events_table(result["items"], "events")
    pages = max(1, -(-result["total"] // size))
    previous, label, following = st.columns([1, 2, 1])
    if previous.button("← Newer", disabled=page == 0):
        st.session_state.events_page = page - 1
        st.rerun()
    label.markdown(f"<div style='text-align:center'>page {page + 1} of {pages}</div>", unsafe_allow_html=True)
    if following.button("Older →", disabled=page + 1 >= pages):
        st.session_state.events_page = page + 1
        st.rerun()


def review_page() -> None:
    st.header("Needs review")
    st.caption("Events with no plate read, or a read below the confidence threshold."
               + ("" if is_admin() else " Only an admin can correct plates."))
    result = get("/events", needs_review=True, limit=20)
    st.caption(f"{result['total']} waiting")
    for event in result["items"]:
        with st.container(border=True):
            plate_column, vehicle_column, form_column = st.columns([2, 1.3, 3])
            if event["plate_img"]:
                plate_column.image(image(event["plate_img"]), caption="plate", width="stretch")
            else:
                plate_column.caption("no plate image")
            if event["vehicle_img"]:
                vehicle_column.image(image(event["vehicle_img"]), caption="vehicle", width="stretch")
            when = datetime.fromisoformat(event["event_time"])
            confidence = f"{event['confidence']:.0%}" if event["confidence"] is not None else "no read"
            form_column.markdown(f"**#{event['id']}** · {event['direction']} · {when:%Y-%m-%d %H:%M:%S} · "
                                 f"{event['camera_id']}  \nOCR: **{plate_label(event['plate'])}** ({confidence})")
            if is_admin():
                with form_column.form(f"fix{event['id']}"):
                    text = st.text_input("Correct plate", value=event["plate"] or "", key=f"plate{event['id']}")
                    if st.form_submit_button("Save", type="primary"):
                        try:
                            call("PATCH", f"/events/{event['id']}", json={"plate": text})
                            st.toast(f"Event #{event['id']} saved as {text.upper()}")
                            st.rerun()
                        except ApiError as error:
                            st.error(str(error))


def watchlist_page() -> None:
    st.header("Watchlist")
    hits = get("/events", watchlist_hit=True, limit=50)
    if hits["total"]:
        st.error(f"⚠ {hits['total']} sightings of watchlisted vehicles", icon="🚨")
        events_table(hits["items"], "hits")
    else:
        st.success("No watchlisted vehicle has been seen.")

    entries = get("/watchlist")
    st.subheader(f"Plates on the watchlist ({len(entries)})")
    if is_admin():
        with st.form("add", clear_on_submit=True):
            plate_column, reason_column, button_column = st.columns([2, 4, 1], vertical_alignment="bottom")
            plate = plate_column.text_input("Plate")
            reason = reason_column.text_input("Reason")
            if button_column.form_submit_button("Add", type="primary"):
                try:
                    call("POST", "/watchlist", json={"plate": plate, "reason": reason})
                    st.rerun()
                except ApiError as error:
                    st.error(str(error))
    for entry in entries:
        plate_column, reason_column, added_column, button_column = st.columns([2, 4, 2, 1])
        plate_column.markdown(f"**{entry['plate']}**")
        reason_column.write(entry["reason"])
        added_column.caption(f"added {entry['added_at'][:10]} by {entry['added_by'] or '?'}")
        if is_admin() and button_column.button("Remove", key=f"rm{entry['id']}"):
            call("DELETE", f"/watchlist/{entry['id']}")
            st.rerun()


def stats_page() -> None:
    st.header("Statistics")
    left, right = st.columns(2)
    day = left.date_input("Day", date.today())
    camera = right.selectbox("Camera", ["all"] + get("/cameras"))
    stats = get("/stats/daily", date=day.isoformat(), camera=None if camera == "all" else camera)

    tiles = st.columns(5)
    tiles[0].metric("Entries", stats["entries"])
    tiles[1].metric("Exits", stats["exits"])
    tiles[2].metric("Net (entries − exits)", stats["entries"] - stats["exits"])
    dwell = stats["average_dwell_seconds"]
    tiles[3].metric("Average stay", f"{dwell / 60:.1f} min" if dwell is not None else "—")
    tiles[4].metric("Peak hour", f"{stats['peak_hour']:02d}:00" if stats["peak_hour"] is not None else "—")
    st.caption(f"{stats['unique_plates']} different plates · {stats['needs_review']} events need review · "
               f"{stats['watchlist_hits']} watchlist sightings")
    if not stats["entries"] + stats["exits"]:
        st.info("No events on this day.")
        return

    hourly = pd.DataFrame(
        [{"hour": h, "direction": "Entries", "vehicles": n} for h, n in enumerate(stats["entries_per_hour"])]
        + [{"hour": h, "direction": "Exits", "vehicles": n} for h, n in enumerate(stats["exits_per_hour"])]
    )
    hourly["label"] = hourly["hour"].map(lambda h: f"{h:02d}:00")
    axis = dict(grid=False)
    chart = alt.Chart(hourly, title="Vehicles per hour").mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        x=alt.X("label:O", title=None, sort=None, axis=alt.Axis(labelAngle=0, **axis)),
        xOffset=alt.XOffset("direction:N", sort=["Entries", "Exits"]),
        y=alt.Y("vehicles:Q", title="vehicles", axis=alt.Axis(tickMinStep=1, gridOpacity=0.25, domain=False)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Entries", "Exits"], range=[ENTRY, EXIT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="hour"), alt.Tooltip("direction:N"), alt.Tooltip("vehicles:Q")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")

    types = pd.DataFrame(sorted(stats["by_vehicle_type"].items(), key=lambda kv: -kv[1]), columns=["type", "entries"])
    bars = alt.Chart(types, title="Entries by vehicle type").mark_bar(
        cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=ENTRY, size=22
    ).encode(
        y=alt.Y("type:N", sort="-x", title=None, axis=alt.Axis(**axis)),
        x=alt.X("entries:Q", title="entries", axis=alt.Axis(tickMinStep=1, gridOpacity=0.25, domain=False)),
        tooltip=["type", "entries"],
    )
    st.altair_chart(bars.properties(height=44 * len(types) + 80), width="stretch")
    with st.expander("Table view"):
        table = pd.DataFrame({"hour": [f"{h:02d}:00" for h in range(24)],
                              "entries": stats["entries_per_hour"], "exits": stats["exits_per_hour"]})
        st.dataframe(table[(table.entries > 0) | (table.exits > 0)], hide_index=True)


# ---- layout ------------------------------------------------------------------------------------

PAGES = {"Live": live_page, "Events": events_page, "Needs review": review_page,
         "Watchlist": watchlist_page, "Statistics": stats_page}


def main() -> None:
    if not st.session_state.get("token"):
        login_page()
        return
    with st.sidebar:
        st.markdown(f"### 🚗 Vehicle Monitoring\nLogged in as **{st.session_state.username}** ({st.session_state.role})")
        choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
    try:
        PAGES[choice]()
    except ApiError as error:
        st.error(str(error))


main()
