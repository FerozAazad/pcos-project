(function () {
  const WARNING_DELAY_MS = 9 * 60 * 1000;
  const TIMEOUT_DELAY_MS = 10 * 60 * 1000;
  const RESET_EVENTS = ["mousemove", "click", "keypress", "scroll"];
  let warningTimer = null;
  let logoutTimer = null;
  let overlay = null;

  function createOverlay() {
    if (overlay) {
      return overlay;
    }

    overlay = document.createElement("div");
    overlay.id = "session-timeout-warning";
    overlay.style.position = "fixed";
    overlay.style.right = "24px";
    overlay.style.bottom = "24px";
    overlay.style.zIndex = "9999";
    overlay.style.maxWidth = "360px";
    overlay.style.padding = "18px";
    overlay.style.border = "1px solid rgba(148, 163, 184, 0.18)";
    overlay.style.borderRadius = "18px";
    overlay.style.background = "#071729";
    overlay.style.boxShadow = "0 18px 48px rgba(2, 8, 23, 0.34)";
    overlay.style.color = "#ffffff";
    overlay.style.fontFamily = "\"Manrope\", sans-serif";
    overlay.style.display = "none";

    const message = document.createElement("p");
    message.textContent = "⚠️ Your session will expire in 1 minute due to inactivity.";
    message.style.margin = "0 0 14px";
    message.style.lineHeight = "1.6";
    message.style.fontSize = "0.95rem";
    message.style.fontWeight = "700";

    const actions = document.createElement("div");
    actions.style.display = "flex";
    actions.style.gap = "10px";
    actions.style.flexWrap = "wrap";

    const stayLoggedInButton = document.createElement("button");
    stayLoggedInButton.type = "button";
    stayLoggedInButton.textContent = "Stay Logged In";
    stayLoggedInButton.style.padding = "0.75rem 1rem";
    stayLoggedInButton.style.border = "0";
    stayLoggedInButton.style.borderRadius = "999px";
    stayLoggedInButton.style.background = "#38bdf8";
    stayLoggedInButton.style.color = "#03111f";
    stayLoggedInButton.style.font = "700 0.92rem Manrope, sans-serif";
    stayLoggedInButton.style.cursor = "pointer";
    stayLoggedInButton.addEventListener("click", resetSessionTimers);

    const logoutButton = document.createElement("button");
    logoutButton.type = "button";
    logoutButton.textContent = "Logout Now";
    logoutButton.style.padding = "0.75rem 1rem";
    logoutButton.style.border = "1px solid rgba(255, 255, 255, 0.16)";
    logoutButton.style.borderRadius = "999px";
    logoutButton.style.background = "transparent";
    logoutButton.style.color = "#ffffff";
    logoutButton.style.font = "700 0.92rem Manrope, sans-serif";
    logoutButton.style.cursor = "pointer";
    logoutButton.addEventListener("click", redirectToLogout);

    actions.appendChild(stayLoggedInButton);
    actions.appendChild(logoutButton);
    overlay.appendChild(message);
    overlay.appendChild(actions);
    document.body.appendChild(overlay);

    return overlay;
  }

  function showWarning() {
    createOverlay().style.display = "block";
  }

  function hideWarning() {
    if (overlay) {
      overlay.style.display = "none";
    }
  }

  function redirectToLogout() {
    window.location.href = "/logout";
  }

  function clearTimers() {
    if (warningTimer) {
      window.clearTimeout(warningTimer);
      warningTimer = null;
    }
    if (logoutTimer) {
      window.clearTimeout(logoutTimer);
      logoutTimer = null;
    }
  }

  function resetSessionTimers() {
    hideWarning();
    clearTimers();
    warningTimer = window.setTimeout(showWarning, WARNING_DELAY_MS);
    logoutTimer = window.setTimeout(redirectToLogout, TIMEOUT_DELAY_MS);
  }

  function initializeSessionTimeout() {
    createOverlay();
    RESET_EVENTS.forEach((eventName) => {
      window.addEventListener(eventName, resetSessionTimers, { passive: true });
    });
    resetSessionTimers();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initializeSessionTimeout);
  } else {
    initializeSessionTimeout();
  }
})();
