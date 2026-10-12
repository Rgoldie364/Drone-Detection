// Main menu UI; API requests and screen rendering are coordinated here.
document.addEventListener("DOMContentLoaded", () => {
	const backendUrl = window.DRONE_BACKEND_URL || "http://localhost:8000";

	// Apply the shared dark application surface and light-on-dark text colors.
	Object.assign(document.body.style, {
		margin: "0",
		minHeight: "100vh",
		display: "flex",
		justifyContent: "center",
		alignItems: "center",
		backgroundColor: "#333333",
		fontFamily: "Arial, sans-serif",
		color: "white"
	});

	const buttonStyle = {
		padding: "14px",
		border: "none",
		borderRadius: "4px",
		backgroundColor: "#bdbdbd",
		color: "black",
		fontSize: "18px",
		cursor: "pointer"
	};

	// Reuse one button factory so menu actions share styling and event wiring.
	function createButton(label, onClick) {
		const button = document.createElement("button");
		button.textContent = label;
		Object.assign(button.style, buttonStyle);
		button.addEventListener("click", onClick);
		return button;
	}

	function createVersionLabel() {
		const version = document.createElement("div");
		version.textContent = "v0.0.5";
		Object.assign(version.style, {
			position: "fixed",
			bottom: "12px",
			right: "16px",
			color: "white",
			fontSize: "14px"
		});
		return version;
	}

	function createAppTitle() {
		const title = document.createElement("h1");
		title.textContent = "RT Drone Detection";
		Object.assign(title.style, {
			position: "fixed",
			top: "13%",
			left: "50%",
			transform: "translateX(-50%)",
			margin: "0",
			color: "white",
			fontSize: "28px",
			whiteSpace: "nowrap"
		});
		return title;
	}

	// Show either the live location map or a centered informational message.
	function showDisplay(displayMessage = "", onBack = showMainMenu) {
		document.body.innerHTML = "";
		document.body.style.display = "block";

		const mapContainer = document.createElement("div");
		mapContainer.id = "map";
		Object.assign(mapContainer.style, {
			position: "fixed",
			inset: "0",
			backgroundColor: displayMessage ? "#333333" : "#d8e0e5"
		});
		document.body.appendChild(mapContainer);

		const backButton = createButton("Back", () => {
			document.body.style.display = "flex";
			onBack();
		});
		Object.assign(backButton.style, {
			position: "fixed",
			top: "16px",
			right: "16px",
			zIndex: "1000",
			color: "black"
		});
		document.body.appendChild(backButton);

		const status = document.createElement("p");
		status.textContent = displayMessage || "Finding your current location...";
		Object.assign(status.style, {
			position: "fixed",
			top: displayMessage ? "50%" : "16px",
			left: displayMessage ? "50%" : "16px",
			transform: displayMessage ? "translate(-50%, -50%)" : "none",
			zIndex: "1000",
			margin: "0",
			padding: displayMessage ? "0" : "10px",
			backgroundColor: displayMessage ? "transparent" : "white",
			color: displayMessage ? "white" : "black",
			fontSize: displayMessage ? "24px" : "16px",
			borderRadius: "4px"
		});
		document.body.appendChild(status);

		if (displayMessage) {
			return;
		}

		if (!window.L || !navigator.geolocation) {
			status.textContent = "Map or location services are unavailable.";
			return;
		}

		let latestLocation = null;
		let map = null;
		let locationMarker = null;
		let pendingTestPointLocation = null;
		const pointMarkers = new Map();
		let pointRequestInProgress = false;
		const legend = document.createElement("div");
		Object.assign(legend.style, {
			position: "fixed",
			top: "76px",
			right: "16px",
			zIndex: "1000",
			display: "flex",
			flexDirection: "column",
			gap: "8px",
			padding: "10px",
			backgroundColor: "white",
			color: "black",
			fontSize: "13px",
			borderRadius: "4px"
		});

		const legendItems = new Map();
		function addLegendItem(color, label) {
			if (legendItems.has(label)) {
				return;
			}

			const item = document.createElement("div");
			Object.assign(item.style, {
				display: "flex",
				alignItems: "center",
				gap: "8px"
			});

			const swatch = document.createElement("span");
			Object.assign(swatch.style, {
				width: "10px",
				height: "10px",
				borderRadius: "50%",
				backgroundColor: color,
				flexShrink: "0"
			});
			item.appendChild(swatch);
			item.appendChild(document.createTextNode(label));
			legend.appendChild(item);
			legendItems.set(label, item);
		}
		addLegendItem("#22c55e", "Your location");
		const testPointButton = document.createElement("button");
		testPointButton.type = "button";
		testPointButton.textContent = "Run 10s point test";
		testPointButton.disabled = true;
		Object.assign(testPointButton.style, {
			padding: "6px 8px",
			border: "none",
			borderRadius: "4px",
			backgroundColor: "#bdbdbd",
			color: "black",
			cursor: "pointer"
		});
		testPointButton.addEventListener("click", addTestPoint);
		legend.appendChild(testPointButton);
		document.body.appendChild(legend);

		function createMarkerTooltip(label, latitude, longitude) {
			const tooltip = document.createElement("div");
			const name = document.createElement("div");
			name.textContent = label;
			const coordinates = document.createElement("div");
			coordinates.textContent = `${latitude.toFixed(5)}, ${longitude.toFixed(5)}`;
			tooltip.append(name, coordinates);
			return tooltip;
		}

		function showTestPointIfOffscreen(location) {
			if (!map) {
				return;
			}
			const coordinates = [location.latitude, location.longitude];
			if (!map.getBounds().contains(coordinates)) {
				map.panTo(coordinates, { animate: false });
			}
		}

		async function removeMapPoint(pointId) {
			try {
				const response = await fetch(`${backendUrl}/api/map/points/${pointId}`, {
					method: "DELETE"
				});
				if (!response.ok) {
					throw new Error(`Backend returned ${response.status}`);
				}
				await refreshMapPoints();
			} catch (error) {
				alert(`Unable to remove map point: ${error.message}`);
			}
		}

		function createPointPopup(point) {
			const popup = document.createElement("div");
			const label = document.createElement("div");
			label.textContent = point.label;
			const removeButton = document.createElement("button");
			removeButton.type = "button";
			removeButton.textContent = "Remove point";
			removeButton.addEventListener("click", () => removeMapPoint(point.id));
			popup.append(label, removeButton);
			return popup;
		}

		async function refreshMapPoints() {
			if (!map || pointRequestInProgress) {
				return;
			}

			pointRequestInProgress = true;
			try {
				const response = await fetch(`${backendUrl}/api/map/points`);
				if (!response.ok) {
					return;
				}

				const result = await response.json();
				const points = result.points || [];
				const activePointIds = new Set(points.map((point) => point.id));
				const activeLabels = new Set(points.map((point) => point.label));

				pointMarkers.forEach((marker, pointId) => {
					if (!activePointIds.has(pointId)) {
						map.removeLayer(marker);
						pointMarkers.delete(pointId);
					}
				});
				legendItems.forEach((item, label) => {
					if (label !== "Your location" && !activeLabels.has(label)) {
						item.remove();
						legendItems.delete(label);
					}
				});

				points.forEach((point) => {
					addLegendItem("#3b82f6", point.label);
					let marker = pointMarkers.get(point.id);
					if (!marker) {
						marker = L.circleMarker([point.latitude, point.longitude], {
							radius: 7,
							color: "#1d4ed8",
							fillColor: "#3b82f6",
							fillOpacity: 1,
							weight: 2
						}).addTo(map);
						marker.bindTooltip(
							createMarkerTooltip(point.label, point.latitude, point.longitude),
							{ permanent: true, direction: "bottom", offset: [0, 8] }
						);
						marker.bindPopup(createPointPopup(point));
						pointMarkers.set(point.id, marker);
						return;
					}

					marker.setLatLng([point.latitude, point.longitude]);
					marker.setTooltipContent(
						createMarkerTooltip(point.label, point.latitude, point.longitude)
					);
					marker.setPopupContent(createPointPopup(point));
				});
			} catch (error) {
				// Keep the map responsive if the point feed is temporarily unavailable.
			} finally {
				pointRequestInProgress = false;
			}
		}

		function getRandomNearbyLocation(center, maximumDistanceMeters) {
			const earthRadiusMeters = 6371000;
			const distance = Math.sqrt(Math.random()) * maximumDistanceMeters;
			const bearing = Math.random() * 2 * Math.PI;
			const angularDistance = distance / earthRadiusMeters;
			const latitude = center[0] * Math.PI / 180;
			const longitude = center[1] * Math.PI / 180;
			const destinationLatitude = Math.asin(
				Math.sin(latitude) * Math.cos(angularDistance)
				+ Math.cos(latitude) * Math.sin(angularDistance) * Math.cos(bearing)
			);
			const destinationLongitude = longitude + Math.atan2(
				Math.sin(bearing) * Math.sin(angularDistance) * Math.cos(latitude),
				Math.cos(angularDistance) - Math.sin(latitude) * Math.sin(destinationLatitude)
			);

			return {
				latitude: destinationLatitude * 180 / Math.PI,
				longitude: ((destinationLongitude * 180 / Math.PI + 540) % 360) - 180
			};
		}

		async function addTestPoint() {
			if (!latestLocation) {
				return;
			}

			const testLocation = getRandomNearbyLocation(latestLocation, 1000);
			pendingTestPointLocation = testLocation;
			testPointButton.disabled = true;
			try {
				const response = await fetch(`${backendUrl}/api/map/points`, {
					method: "POST",
					headers: { "Content-Type": "application/json" },
					body: JSON.stringify({
						label: "DJI mini 4k",
						latitude: testLocation.latitude,
						longitude: testLocation.longitude,
						lifetime_seconds: 10
					})
				});
				if (!response.ok) {
					throw new Error(`Backend returned ${response.status}`);
				}
				showTestPointIfOffscreen(testLocation);
				pendingTestPointLocation = null;
				await refreshMapPoints();
			} catch (error) {
				pendingTestPointLocation = null;
				alert(`Unable to add map point: ${error.message}`);
			} finally {
				testPointButton.disabled = !latestLocation;
			}
		}

		// GPS fixes arrive asynchronously; the timer renders the latest fix every 500 ms.
		const locationWatchId = navigator.geolocation.watchPosition(
			(position) => {
				latestLocation = [position.coords.latitude, position.coords.longitude];
				testPointButton.disabled = false;
			},
			(error) => {
				status.textContent = `Unable to find your location: ${error.message}`;
			},
			{ enableHighAccuracy: true, maximumAge: 0 }
		);

		const locationRefreshInterval = setInterval(() => {
			if (!latestLocation) {
				return;
			}

			if (!map) {
				map = L.map(mapContainer, { zoomControl: true });
				L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
					maxZoom: 17,
					attribution: "Map data: &copy; OpenStreetMap contributors, SRTM | Map style: &copy; OpenTopoMap"
				}).addTo(map);
				map.setView(latestLocation, 18);
				if (pendingTestPointLocation) {
					showTestPointIfOffscreen(pendingTestPointLocation);
					pendingTestPointLocation = null;
				}
				locationMarker = L.circleMarker(latestLocation, {
					radius: 8,
					color: "#14532d",
					fillColor: "#22c55e",
					fillOpacity: 1,
					weight: 2
				}).addTo(map);
				locationMarker.bindTooltip(
					createMarkerTooltip("Your location", latestLocation[0], latestLocation[1]),
					{ permanent: true, direction: "bottom", offset: [0, 8] }
				);
				L.control.scale({ imperial: false, maxWidth: 120 }).addTo(map);
				status.remove();
				return;
			}

			locationMarker.setLatLng(latestLocation);
			locationMarker.setTooltipContent(
				createMarkerTooltip("Your location", latestLocation[0], latestLocation[1])
			);
			refreshMapPoints();
		}, 500);

		backButton.addEventListener("click", () => {
			// Stop both recurring tasks when leaving the map screen.
			clearInterval(locationRefreshInterval);
			navigator.geolocation.clearWatch(locationWatchId);
		});
	}

	// Render a stored file inside the app so Back returns to its database list.
	function showFile(filename) {
		document.body.innerHTML = "";

		const fileView = document.createElement("div");
		Object.assign(fileView.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "80vw",
			height: "80vh",
			color: "white"
		});

		const title = document.createElement("h1");
		title.textContent = filename;
		title.style.textAlign = "center";
		fileView.appendChild(title);

		const fileFrame = document.createElement("iframe");
		fileFrame.src = `${backendUrl}/api/database/files/${encodeURIComponent(filename)}`;
		fileFrame.title = `Viewing ${filename}`;
		fileFrame.style.flex = "1";
		fileFrame.style.backgroundColor = "white";
		fileView.appendChild(fileFrame);

		fileView.appendChild(createButton("Back", displayDatabase));
		document.body.appendChild(fileView);
		document.body.appendChild(createVersionLabel());
	}

	// Fetch database entries and create a view link for each uploaded file.
	async function displayDatabase() {
		document.body.innerHTML = "";

		const databaseView = document.createElement("div");
		Object.assign(databaseView.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "420px",
			color: "white"
		});

		const title = document.createElement("h1");
		title.textContent = "Database";
		title.style.textAlign = "center";
		databaseView.appendChild(title);

		const status = document.createElement("p");
		status.textContent = "Loading database...";
		databaseView.appendChild(status);

		databaseView.appendChild(createButton("Back", showSettings));
		document.body.appendChild(databaseView);
		document.body.appendChild(createVersionLabel());

		try {
			const response = await fetch(`${backendUrl}/api/database`);
			if (!response.ok) {
				throw new Error(`Backend returned ${response.status}`);
			}

			const database = await response.json();
			status.textContent = "";
			const entries = Array.isArray(database)
				? database
				: database.fingerprints || [];

			if (entries.length === 0) {
				showDisplay("Database is Empty", showSettings);
				return;
			}

			const list = document.createElement("ul");
			entries.forEach((entry) => {
				const item = document.createElement("li");
				if (typeof entry === "string") {
					item.textContent = `${entry} `;
					const viewLink = document.createElement("a");
					viewLink.textContent = "View";
					viewLink.href = `${backendUrl}/api/database/files/${encodeURIComponent(entry)}`;
					viewLink.addEventListener("click", (event) => {
						event.preventDefault();
						showFile(entry);
					});
					item.appendChild(viewLink);
				} else {
					item.textContent = JSON.stringify(entry);
				}
				list.appendChild(item);
			});
			databaseView.insertBefore(list, status.nextSibling);
		} catch (error) {
			status.textContent = `Unable to load database: ${error.message}`;
		}
	}

	// Send a JSON fingerprint mutation to the backend.
	async function updateDatabase(method, action) {
		const fingerprint = prompt(`Enter the RF fingerprint to ${action}:`);
		if (fingerprint === null || fingerprint.trim() === "") {
			return;
		}

		try {
			const response = await fetch(`${backendUrl}/api/database`, {
				method,
				headers: {
					"Content-Type": "application/json"
				},
				body: JSON.stringify({ fingerprint: fingerprint.trim() })
			});

			if (!response.ok) {
				throw new Error(`Backend returned ${response.status}`);
			}

			alert(`RF fingerprint ${action} successfully.`);
		} catch (error) {
			alert(`Unable to ${action} RF fingerprint: ${error.message}`);
		}
	}

	// Delete a selected entry after confirmation, then refresh the removal list.
	async function removeFingerprint(fingerprint) {
		if (!confirm(`Remove this RF fingerprint from the database?\n\n${fingerprint}`)) {
			return;
		}

		try {
			const response = await fetch(`${backendUrl}/api/database`, {
				method: "DELETE",
				headers: {
					"Content-Type": "application/json"
				},
				body: JSON.stringify({ fingerprint })
			});

			if (!response.ok) {
				throw new Error(`Backend returned ${response.status}`);
			}

			showRemoveFingerprint();
		} catch (error) {
			alert(`Unable to remove RF fingerprint: ${error.message}`);
		}
	}

	// Build the list of entries that can be removed from persistent storage.
	async function showRemoveFingerprint() {
		document.body.innerHTML = "";

		const removeView = document.createElement("div");
		Object.assign(removeView.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "480px",
			maxHeight: "80vh",
			color: "white",
			overflowY: "auto"
		});

		const title = document.createElement("h1");
		title.textContent = "Remove RF Fingerprint";
		title.style.textAlign = "center";
		removeView.appendChild(title);

		const status = document.createElement("p");
		status.textContent = "Loading database...";
		removeView.appendChild(status);
		removeView.appendChild(createButton("Back", showSettings));
		document.body.appendChild(removeView);
		document.body.appendChild(createVersionLabel());

		try {
			const response = await fetch(`${backendUrl}/api/database`);
			if (!response.ok) {
				throw new Error(`Backend returned ${response.status}`);
			}

			const database = await response.json();
			const entries = Array.isArray(database)
				? database
				: database.fingerprints || [];
			status.textContent = entries.length === 0 ? "The database is empty." : "Select an item to remove:";

			entries.forEach((entry) => {
				const fingerprint = typeof entry === "string"
					? entry
					: entry.fingerprint || entry.id || JSON.stringify(entry);
				const row = document.createElement("div");
				Object.assign(row.style, {
					display: "flex",
					gap: "12px",
					alignItems: "center"
				});

				const label = document.createElement("span");
				label.textContent = typeof entry === "string" ? entry : JSON.stringify(entry);
				label.style.flex = "1";
				row.appendChild(label);
				row.appendChild(createButton("Remove", () => removeFingerprint(fingerprint)));
				removeView.insertBefore(row, removeView.lastElementChild);
			});
		} catch (error) {
			status.textContent = `Unable to load database: ${error.message}`;
		}
	}

	// Upload the selected file as multipart form data without setting its boundary manually.
	function showAddFingerprint() {
		document.body.innerHTML = "";

		const uploadView = document.createElement("div");
		Object.assign(uploadView.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "360px",
			color: "white"
		});

		const title = document.createElement("h1");
		title.textContent = "Add RF Fingerprint";
		title.style.textAlign = "center";
		uploadView.appendChild(title);

		const fileInput = document.createElement("input");
		fileInput.type = "file";
			fileInput.style.color = "black";
		uploadView.appendChild(fileInput);

		const status = document.createElement("p");
		uploadView.appendChild(status);

		const addButton = createButton("Add File to Database", async () => {
			const file = fileInput.files[0];
			if (!file) {
				status.textContent = "Select a file first.";
				return;
			}

			const formData = new FormData();
			formData.append("file", file);
			addButton.disabled = true;
			status.textContent = "Uploading file...";

			try {
				const response = await fetch(`${backendUrl}/api/database/upload`, {
					method: "POST",
					body: formData
				});

				if (!response.ok) {
					throw new Error(`Backend returned ${response.status}`);
				}

				status.textContent = "RF fingerprint file added to the database.";
				fileInput.value = "";
			} catch (error) {
				status.textContent = `Unable to add file: ${error.message}`;
			} finally {
				addButton.disabled = false;
			}
		});
		uploadView.appendChild(addButton);
		uploadView.appendChild(createButton("Back", showSettings));

		document.body.appendChild(uploadView);
		document.body.appendChild(createVersionLabel());
	}

	// Use the lightweight endpoint so connection checks do not download the database.
	async function connectToBackend() {
		const controller = new AbortController();
		const timeout = setTimeout(() => controller.abort(), 3000);
		try {
			const response = await fetch(`${backendUrl}/api/health`, {
				signal: controller.signal
			});
			if (!response.ok) {
				throw new Error(`Backend returned ${response.status}`);
			}
			return true;
		} catch (error) {
			return false;
		} finally {
			clearTimeout(timeout);
		}
	}

	// Show the reconnect action only when the backend health request fails.
	async function showMainMenu() {
		const connected = await connectToBackend();
		const showReconnectButton = !connected;
		document.body.innerHTML = "";

		const menu = document.createElement("div");
		Object.assign(menu.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "260px"
		});

		menu.appendChild(createButton("Display", () => showDisplay()));
		menu.appendChild(createButton("Settings", showSettings));
		if (showReconnectButton) {
			menu.appendChild(createButton("Reconnect", showMainMenu));
		}
		menu.appendChild(createButton("Exit", () => window.close()));

		document.body.appendChild(menu);
		document.body.appendChild(createAppTitle());
		document.body.appendChild(createVersionLabel());
	}

	// Assemble database actions and return navigation for the settings screen.
	function showSettings() {
		document.body.innerHTML = "";

		const settings = document.createElement("div");
		Object.assign(settings.style, {
			display: "flex",
			flexDirection: "column",
			gap: "16px",
			width: "320px"
		});

		const title = document.createElement("h1");
		title.textContent = "Settings";
		title.style.color = "white";
		title.style.textAlign = "center";
		settings.appendChild(title);

		settings.appendChild(createButton("Display Database", displayDatabase));
		settings.appendChild(createButton("Add RF Fingerprints to Database", showAddFingerprint));
		settings.appendChild(createButton("Remove RF Fingerprints", showRemoveFingerprint));

		settings.appendChild(createButton("Back", showMainMenu));
		document.body.appendChild(settings);
		document.body.appendChild(createVersionLabel());
	}

	showMainMenu();
});
