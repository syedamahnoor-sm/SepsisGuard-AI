// Sets data-theme on <html> before the app loads, to avoid a light/dark flash.
// Light is the default; a saved preference ("light", "dark" or "system") is respected.
(function () {
  var theme = "light";
  try {
    var prefs = JSON.parse(window.localStorage.getItem("sepsisguard.prefs.v1") || "{}");
    if (prefs.theme === "dark" || prefs.theme === "light") theme = prefs.theme;
    else if (prefs.theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches) theme = "dark";
  } catch (e) {
    /* storage unavailable: keep light */
  }
  document.documentElement.dataset.theme = theme;
})();
