// Main menu UI
document.addEventListener("DOMContentLoaded", () => {
	const backendUrl = window.DRONE_BACKEND_URL || "http://localhost:8000";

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

	function createButton(label, onClick) {
		const button = document.createElement("button");
		button.textContent = label;
		Object.assign(button.style, buttonStyle);
		button.addEventListener("click", onClick);
		return button;
	}

	function createVersionLabel() {
		const version = document.createElement("div");
		version.textContent = "v0.0.1";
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

	function showDisplay(displayMessage = "") {
		document.body.innerHTML = "";
		document.body.style.display = "block";

		const mapContainer = document.createElement("div");
		mapContainer.id = "map";
		Object.assign(mapContainer.style, {
			position: "fixed",
			inset: "0",
			backgroundColor: "#d8e0e5"
		});
		document.body.appendChild(mapContainer);

		const backButton = createButton("Back", () => {
			document.body.style.display = "flex";
			showMainMenu();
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
			top: "16px",
			left: "16px",
			zIndex: "1000",
			margin: "0",
			padding: "10px",
			backgroundColor: "white",
			color: "black",
			borderRadius: "4px"
		});
		document.body.appendChild(status);

		if (!window.L || !navigator.geolocation) {
			if (!displayMessage) {
				status.textContent = "Map or location services are unavailable.";
			}
			return;
		}

		navigator.geolocation.getCurrentPosition(
			(position) => {
				if (!displayMessage) {
					status.remove();
				}
				const center = [position.coords.latitude, position.coords.longitude];
				const map = L.map(mapContainer, { zoomControl: true });
				L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
					maxZoom: 17,
					attribution: "Map data: &copy; OpenStreetMap contributors, SRTM | Map style: &copy; OpenTopoMap"
				}).addTo(map);
				map.setView(center, 18);
				L.circleMarker(center, {
					radius: 8,
					color: "#14532d",
					fillColor: "#22c55e",
					fillOpacity: 1,
					weight: 2
				}).addTo(map);
				L.control.scale({ imperial: false, maxWidth: 120 }).addTo(map);
			},
			(error) => {
				if (!displayMessage) {
					status.textContent = `Unable to find your location: ${error.message}`;
				}
			}
		);
	}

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
				showDisplay("Database is Empty");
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

		menu.appendChild(createButton("Display", showDisplay));
		menu.appendChild(createButton("Settings", showSettings));
		if (showReconnectButton) {
			menu.appendChild(createButton("Reconnect", showMainMenu));
		}
		menu.appendChild(createButton("Exit", () => window.close()));

		document.body.appendChild(menu);
		document.body.appendChild(createAppTitle());
		document.body.appendChild(createVersionLabel());
	}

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
