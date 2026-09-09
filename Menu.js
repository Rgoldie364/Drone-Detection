// Main menu UI
document.addEventListener("DOMContentLoaded", () => {
	document.body.innerHTML = "";
	Object.assign(document.body.style, {
		margin: "0",
		minHeight: "100vh",
		display: "flex",
		justifyContent: "center",
		alignItems: "center",
		backgroundColor: "#333333",
		fontFamily: "Arial, sans-serif"
	});

	const menu = document.createElement("div");
	Object.assign(menu.style, {
		display: "flex",
		flexDirection: "column",
		gap: "16px",
		width: "220px"
	});

	[
		["Display", "The display screen will be implemented later."],
		["Settings", "Settings will be implemented later."],
		["Exit", null]
	].forEach(([label, message]) => {
		const button = document.createElement("button");
		button.textContent = label;
		Object.assign(button.style, {
			padding: "14px",
			border: "none",
			borderRadius: "4px",
			backgroundColor: "#bdbdbd",
			color: "white",
			fontSize: "18px",
			cursor: "pointer"
		});

		button.addEventListener("click", () => {
			if (label === "Exit") {
				window.close();
			} else {
				alert(message);
			}
		});
		menu.appendChild(button);
	});

	document.body.appendChild(menu);
});
