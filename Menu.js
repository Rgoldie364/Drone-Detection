// The server serves this interface and its API from the same origin.
(() => {
  const base = (window.DRONE_BACKEND_URL || "").replace(/\/$/, "");
  const screens = new Map([...document.querySelectorAll("[data-view]")].map(el => [el.dataset.view, el]));
  const classes = { mini4k: "Mini 4K link", wifi: "Ordinary Wi-Fi", bluetooth: "Bluetooth",
    background: "Background noise", unknown: "Unknown" };
  const $ = id => document.getElementById(id);
  let current = "";
  let screenRequests = new AbortController();
  let closeMap = null;

  function connection(ok) {
    $("connection").dataset.state = ok ? "ok" : "down";
    $("connection").textContent = ok ? "Server connected" : "Server unavailable";
    $("retry").hidden = ok;
  }

  async function api(route, options = {}) {
    let response;
    try {
      response = await fetch(base + route, { signal: screenRequests.signal, ...options });
    } catch (error) {
      if (error.name !== "AbortError") connection(false);
      throw error;
    }
    if (!response.ok) {
      if (response.status >= 500) connection(false);
      const msg = await response.json().catch(() => ({}));
      throw new Error(msg.error || "Server returned " + response.status);
    }
    connection(true);
    return response.json();
  }

  function jsonOptions(method, data) {
    return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) };
  }

  function element(tag, text, css) {
    const el = document.createElement(tag);
    el.textContent = text;
    if (css) el.className = css;
    return el;
  }

  function button(text, click, css) {
    const el = element("button", text, css);
    el.type = "button";
    el.addEventListener("click", click);
    return el;
  }

  function show(view) {
    screenRequests.abort();
    screenRequests = new AbortController();
    if (closeMap) { closeMap(); closeMap = null; }
    if (current === "file") {
      for (const id of ["preview", "capture-image", "reference-image"]) $(id).removeAttribute("src");
    }
    current = view;
    for (const [name, screen] of screens) screen.hidden = name !== view;
    screens.get(view).querySelector("h1").focus({ preventScroll: true });
    window.scrollTo(0, 0);
    if (view === "home") checkConnection();
    if (view === "display") closeMap = showDisplay();
    if (view === "library" || view === "remove") listEntries(view);
  }

  async function checkConnection() {
    $("home-note").textContent = "";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    const signal = screenRequests.signal;
    signal.addEventListener("abort", () => controller.abort(), { once: true });
    try {
      await api("/api/health", { signal: controller.signal });
    } catch {
      if (!signal.aborted) {
        connection(false);
        $("home-note").textContent = "Start the local server with python main.py, then reconnect.";
      }
    } finally {
      clearTimeout(timer);
    }
  }

  async function listEntries(view) {
    const screen = screens.get(view);
    const list = screen.querySelector(".entries");
    const status = screen.querySelector(".notice");
    const signal = screenRequests.signal;
    list.replaceChildren();
    status.textContent = "Loading recordings…";
    try {
      const { entries } = await api("/api/database");
      if (signal.aborted) return;
      status.textContent = entries.length ? entries.length + (entries.length === 1 ? " entry" : " entries") : "No fingerprints stored.";
      for (const entry of entries) {
        const item = document.createElement("li");
        const info = element("div", "");
        info.append(element("strong", entry.fingerprint), element("span",
          [classes[entry.signal_class] || entry.signal_class || "Unlabeled",
            entry.session_id && "Session " + entry.session_id,
            entry.filename ? entry.size + " bytes" : "Text entry"].filter(Boolean).join(" · "), "meta"));
        if (entry.proposed_identification) {
          info.append(element("span", "Proposed ID · " + entry.proposed_identification, "meta"));
        }
        item.append(info);
        if (view === "remove") {
          item.append(button("Remove", async event => {
            if (!confirm("Remove this RF fingerprint?\n\n" + entry.fingerprint)) return;
            const control = event.currentTarget;
            control.disabled = true;
            try {
              await api("/api/database", jsonOptions("DELETE", { fingerprint: entry.fingerprint, id: entry.id }));
              if (!signal.aborted) await listEntries(view);
            } catch (err) {
              if (!signal.aborted) { status.textContent = err.message; control.disabled = false; }
            }
          }, "danger"));
        } else if (entry.filename) {
          item.append(button("View file", () => openRecording(entry, entries), "action-link"));
        }
        list.append(item);
      }
    } catch (err) {
      if (!signal.aborted) status.textContent = "Unable to load recordings. " + err.message;
    }
  }

  function fileUrl(entry) {
    return base + "/api/database/files/" + encodeURIComponent(entry.filename) + "?id=" + entry.id;
  }

  function isImageRecording(entry) {
    return /\.(png|jpe?g)$/i.test(entry.filename || "");
  }

  function openRecording(entry, entries) {
    screens.get("file").querySelector("h1").textContent = entry.filename;
    show("file");
    $("recording-class").textContent = "Recorded class · " + (classes[entry.signal_class] || entry.signal_class || "Unlabeled");
    const image = isImageRecording(entry);
    $("spectrograms").hidden = !image;
    $("preview").hidden = image;
    $(image ? "capture-image" : "preview").src = fileUrl(entry);

    const choice = $("reference-choice");
    choice.replaceChildren();
    if (image && (!entry.signal_class || entry.signal_class === "unknown")) {
      for (const other of entries) {
        if (other.id === entry.id || !isImageRecording(other) || !other.signal_class || other.signal_class === "unknown") continue;
        const label = classes[other.signal_class] || other.signal_class;
        const option = new Option(other.filename + " · " + label + " (#" + other.id + ")", fileUrl(other));
        choice.add(option);
        if (entry.session_id === "demo-unknown" && other.session_id === "demo-identified") option.selected = true;
      }
    }
    $("reference-panel").hidden = !choice.length;
    if (choice.length) $("reference-image").src = choice.value;

    const form = $("identification-form");
    form.dataset.recordingId = entry.id;
    form.elements.proposal.value = entry.proposed_identification || "";
    form.elements.proposal.disabled = false;
    form.querySelector("button").disabled = false;
    form.querySelector(".notice").textContent = "";
  }

  $("reference-choice").addEventListener("change", event => {
    $("reference-image").src = event.target.value;
  });

  $("identification-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const field = form.elements.proposal;
    const submit = form.querySelector("button");
    const status = form.querySelector(".notice");
    const signal = screenRequests.signal;
    field.disabled = submit.disabled = true;
    status.textContent = "Saving…";
    try {
      const saved = await api("/api/database/identification", jsonOptions("POST", {
        id: Number(form.dataset.recordingId), proposed_identification: field.value
      }));
      if (!signal.aborted) {
        field.value = saved.proposed_identification || "";
        status.textContent = saved.proposed_identification ? "Identification saved." : "Identification cleared.";
      }
    } catch (err) {
      if (!signal.aborted) status.textContent = err.message;
    } finally {
      if (!signal.aborted) field.disabled = submit.disabled = false;
    }
  });

  $("upload-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const submit = form.querySelector("[type=submit]");
    const status = form.querySelector(".notice");
    const signal = screenRequests.signal;
    submit.disabled = true;
    status.textContent = "Saving recording…";
    try {
      await api("/api/database/upload", { method: "POST", body: new FormData(form) });
      if (!signal.aborted) { form.reset(); status.textContent = "Recording saved."; }
    } catch (err) {
      if (!signal.aborted) status.textContent = err.message;
    } finally {
      submit.disabled = false;
    }
  });

  // Spherical destination from an explicit origin. Keep longitudes on its map copy
  // so a sector that crosses the date line stays local to its receiver.
  function destination([latitude, longitude], bearing, meters) {
    const rad = Math.PI / 180;
    const lat = latitude * rad, angle = bearing * rad, arc = meters / 6371000;
    const y = Math.asin(Math.sin(lat) * Math.cos(arc) + Math.cos(lat) * Math.sin(arc) * Math.cos(angle));
    const dx = Math.atan2(Math.sin(angle) * Math.sin(arc) * Math.cos(lat), Math.cos(arc) - Math.sin(lat) * Math.sin(y));
    return [y / rad, longitude + dx / rad];
  }

  function hasBearing(point) {
    return point.source === "rf" && point.status !== "unavailable" &&
      [point.receiver_latitude, point.receiver_longitude, point.bearing_deg, point.uncertainty_deg].every(Number.isFinite);
  }

  function sector(point) {
    if (!hasBearing(point)) return null;
    const origin = [point.receiver_latitude, point.receiver_longitude];
    const heading = (point.reference_heading_deg || 0) + point.bearing_deg;
    const half = point.uncertainty_deg;
    if (half === 0) return [origin, destination(origin, heading, 350)];
    const points = [origin];
    const steps = Math.max(2, Math.ceil(2 * half / 4));
    for (let i = 0; i <= steps; i++) points.push(destination(origin, heading - half + 2 * half * i / steps, 350));
    return points;
  }

  function describe(point) {
    const parts = [];
    if (point.source === "remote_id") {
      parts.push("Remote ID", Number.isFinite(point.latitude) ? "Reported position" : "Position unavailable");
      if (point.aircraft_id) parts.push(point.aircraft_id);
    } else if (point.source === "rf") {
      parts.push("RF", classes[point.classification] || "Unknown");
      parts.push(hasBearing(point) ? "Bearing " + point.bearing_deg + "° ±" + point.uncertainty_deg + "°" : "Bearing unavailable");
    } else {
      parts.push(point.source === "test" ? "Simulated test point" : "Manual reference point");
    }
    if (point.status !== "current") parts.push(point.status === "stale" ? "Stale" : "Receiver unavailable");
    if (point.linked_event_id != null) parts.push("Matched report " + point.linked_observation_id + " in event " + point.linked_event_id);
    if (point.linked_rf_event_ids?.length) parts.push("Linked RF events " + point.linked_rf_event_ids.join(", "));
    return parts.join(" · ");
  }

  function showDisplay() {
    const signal = screenRequests.signal;
    const feed = $("feed");
    const layers = new Map();
    let map = null, browserMarker = null, watch = null;
    let busy = false, framedEvidence = false, usedBrowserCenter = false, lastList = null;
    feed.replaceChildren();
    $("feed-status").textContent = "Reading observations…";
    $("map-status").textContent = "";
    $("tile-status").textContent = "";
    if (window.L) {
      map = L.map("map").setView([25, 0], 2);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
      }).on("tileerror", () => { $("tile-status").textContent = "Base map tiles unavailable. Observation overlays are local."; }).addTo(map);
      L.control.scale({ imperial: false }).addTo(map);
    } else {
      $("map-status").textContent = "Map controls unavailable. Source observations appear below.";
    }
    if (map && navigator.geolocation) {
      watch = navigator.geolocation.watchPosition(position => {
        if (signal.aborted) return;
        const browserLocation = [position.coords.latitude, position.coords.longitude];
        if (!browserMarker) {
          browserMarker = L.circleMarker(browserLocation, { radius: 5, color: "#265583", fillOpacity: 1 })
            .addTo(map).bindTooltip("Browser location");
        } else browserMarker.setLatLng(browserLocation);
        if (!framedEvidence && !usedBrowserCenter) {
          usedBrowserCenter = true;
          map.setView(browserLocation, 15);
        }
        $("map-status").textContent = "";
      }, () => {
        if (!signal.aborted) $("map-status").textContent = "Browser location unavailable. Observations use their recorded coordinates.";
      }, { maximumAge: 30000 });
    }

    async function dismiss(point) {
      try {
        await api("/api/map/points/" + point.id, { method: "DELETE" });
        if (!signal.aborted) await refresh();
      } catch (err) {
        if (!signal.aborted) $("feed-status").textContent = err.message;
      }
    }

    function draw(point, description) {
      let layer;
      const shape = sector(point);
      if (shape) {
        const options = { color: "#97621c", weight: 2, fillColor: "#e8ab45", fillOpacity: .32,
          dashArray: point.status === "stale" ? "4 4" : null };
        layer = shape.length === 2 ? L.polyline(shape, options) : L.polygon(shape, options);
      } else if (point.source !== "rf" && point.status !== "unavailable" &&
                 Number.isFinite(point.latitude) && Number.isFinite(point.longitude)) {
        const reported = point.source === "remote_id";
        layer = L.circleMarker([point.latitude, point.longitude], { radius: 7, weight: 2, color: reported ? "#125c50" : "#475677",
          fillColor: reported ? "#56dab5" : "#c3c8dc", fillOpacity: .9,
          dashArray: !reported || point.status === "stale" ? "4 3" : null });
      } else return;
      const popup = element("div", "");
      popup.append(element("strong", point.label), element("p", description), button("Remove from map", () => dismiss(point)));
      layer.addTo(map).bindTooltip(element("span", point.label + " · " + description)).bindPopup(popup);
      return layer;
    }

    async function refresh() {
      if (busy || signal.aborted) return;
      busy = true;
      try {
        const { points } = await api("/api/map/points");
        if (signal.aborted) return;
        $("feed-status").textContent = points.length ? points.length + (points.length === 1 ? " source event" : " source events") : "No observations received.";
        const snapshot = JSON.stringify(points);
        if (snapshot === lastList) return;
        lastList = snapshot;
        const active = new Set();
        const rows = document.createDocumentFragment();
        for (const point of points) {
          active.add(point.id);
          const signature = JSON.stringify(point);
          const description = describe(point);
          const old = layers.get(point.id);
          if (map && old?.signature !== signature) {
            if (old?.layer) old.layer.remove();
            layers.set(point.id, { signature, layer: draw(point, description) });
          }
          const row = document.createElement("li");
          row.append(element("strong", point.label), element("span", description, "meta"),
            element("span", "Event " + point.id + " · " + point.trial_id, "meta"),
            element("span", "Received " + new Date(point.received_at).toLocaleTimeString(), "meta"));
          if (point.first_alert_at) row.append(element("span", "First alert " + new Date(point.first_alert_at).toLocaleTimeString(), "meta"));
          row.append(button("Remove", () => dismiss(point), "quiet"));
          rows.append(row);
        }
        for (const [id, item] of layers) if (!active.has(id)) { item.layer?.remove(); layers.delete(id); }
        if (map && !framedEvidence) {
          const visible = [...layers.values()].map(item => item.layer).filter(Boolean);
          if (visible.length) {
            map.fitBounds(L.featureGroup(visible).getBounds(), { padding: [24, 24], maxZoom: 16, animate: false });
            framedEvidence = true;
          }
        }
        feed.replaceChildren(rows);
      } catch (err) {
        if (!signal.aborted) $("feed-status").textContent = "Feed unavailable. Last displayed data may be stale. " + err.message;
      } finally {
        busy = false;
      }
    }

    refresh();
    const timer = setInterval(refresh, 2000);
    return () => {
      clearInterval(timer);
      if (watch !== null) navigator.geolocation.clearWatch(watch);
      if (map) map.remove();
    };
  }

  for (const el of document.querySelectorAll("[data-go]")) el.addEventListener("click", () => show(el.dataset.go));
  $("retry").addEventListener("click", checkConnection);
  $("exit").addEventListener("click", () => { window.close(); $("home-note").textContent = "You can close this tab."; });
  show("home");
})();
