# TrueFlood — interview guide (simple version)

## What is it? (say this first, 20 seconds)

> TrueFlood warns people before a flood.
> Small sensor boxes (ESP32) measure water level, rain, soil wetness and air
> pressure. They send readings over the internet (MQTT). My Python server
> (Flask) checks the readings, decides **NORMAL / WATCH / ALERT**, shows it on
> a live dashboard, and sends a WhatsApp or SMS message when it's dangerous.

## The one smart idea (say this second)

> Alarms come from **simple rules**, like "water above 3 m = ALERT".
> The machine-learning model only gives a **second opinion**.
>
> Why? I tested my ML model against a very simple guess ("tomorrow will be like
> today"), and on the demo data **the simple guess won**. So I didn't trust the
> model to raise alarms. Every alarm shows the reason it fired, so anyone can
> check it.
>
> Then I trained the model again on **real river data** from the US government
> (USGS). There it did beat the simple guess: F1 0.90 vs 0.85, and it caught
> 99% of real floods.

If you remember only one line: **"Rules decide, ML advises, because I tested it."**

---

## How it works (draw this on a whiteboard)

```
Sensor box  ──MQTT──►  Python server  ──►  Dashboard (website)
                          │
                          ├─ 1. Rules      → decide the alarm
                          ├─ 2. ML model   → advice only
                          ├─ 3. Weather    → adds a reason
                          │
                          ├─► Database (SQLite)
                          └─► WhatsApp / SMS alert
```

---

## Resume bullets (copy these)

- Built TrueFlood, an IoT flood warning system: ESP32 sensors → MQTT →
  Flask + SQLite → live dashboard, with WhatsApp/SMS alerts (Twilio).
- Alarms come from clear safety rules that explain every alert; a Random Forest
  model gives advisory forecasts only.
- Tested the ML model against a simple baseline; on real USGS river data it
  reached F1 0.90 (baseline 0.85) with 99% flood recall.
- Added protection: alert API needs a secret key, only sends to approved
  numbers, and has a per-hour message limit. 45 automated tests run on GitHub.

---

## Show it live (3 minutes, no hardware)

Terminal 1:
```powershell
.venv\Scripts\python backend\app.py
```
Terminal 2:
```powershell
.venv\Scripts\python -m http.server 3000 --directory frontend
```
Open http://localhost:3000 and scroll to **Manual Telemetry Inject**.

1. Click inject with default values → node shows **NORMAL**.
2. Set water level `3.6`, rainfall `170` → node shows **ALERT**.
   Point at the **"Why"** box: *"Every alarm tells you why."*
3. Point at the ML bars: *"This is advice only. It can't change the alarm."*
4. Quickly inject `node-2` with the same high values → yellow
   **REGIONAL WATCH** banner: *"Two sensors agree, so it's not a glitch."*

Tip: keep the pressure value the same each time, or the pressure trend looks odd.

---

## Easy answers to common questions

**Why not let ML raise the alarm?**
I tested it, and on the demo data a simple guess did better. A model that
loses to a simple guess shouldn't control a flood alarm.

**What if a sensor stops working?**
If a box goes silent for 60 seconds, the dashboard shows **NO DATA** instead
of an old "NORMAL". An old "everything is fine" is the most dangerous thing a
flood screen can show.

**What stops the alarm flickering on and off?**
The level must stay high for 10 seconds before alerting and stay low for
10 minutes before calming down. But if two different rules fire at once, it
alerts immediately: a real flood shouldn't wait.

**What signal warns earliest?**
Falling air pressure. It drops when a storm is coming, before the river rises.

**How do you stop someone spamming SMS and using up your credit?**
The send button needs a secret key, only approved phone numbers are allowed,
each node waits 5 minutes between messages, and there's a total limit per hour.

**Why SQLite and one server process?**
It's small data with one writer, so SQLite is enough. To grow, I'd move to
Postgres and Redis.

**What would you improve next?**
Real sensors in a real river, and train the model on that river's own data.

---

## What I cleaned up before showing it

| Removed / changed | Why |
|---|---|
| `/api/test-alert` endpoint and its `TEST_SECRET` | A backdoor that sent real SMS while skipping every safety check. Not needed. |
| `force=True` option on alerts | Only that backdoor used it; it skipped the 5-minute wait between messages. |
| Old notes about flow-speed and muddiness (turbidity) sensors | Those sensors were removed from the hardware; the notes only confused readers. |
| Database upgrade code | Kept on purpose: without it, older databases would reject new readings. |
| Test warning spam (about 3,600 lines) | Hid the real result. Now it just says `45 passed`. |
