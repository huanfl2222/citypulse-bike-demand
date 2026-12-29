(function () {
  var saved = null;
  try { saved = localStorage.getItem('citypulse-theme'); } catch (e) {}
  if (saved === 'light') {
    document.documentElement.classList.add('light');
  }
  function createFab() {
    if (document.getElementById('archive-theme-fab')) return;
    var btn = document.createElement('button');
    btn.id = 'archive-theme-fab';
    btn.type = 'button';
    function syncLabel() {
      var isLight = document.documentElement.classList.contains('light');
      btn.textContent = isLight ? '🌙 暗色模式' : '☀️ 浅色模式';
    }
    syncLabel();
    btn.addEventListener('click', function () {
      var isLight = document.documentElement.classList.toggle('light');
      try { localStorage.setItem('citypulse-theme', isLight ? 'light' : 'dark'); } catch (e) {}
      syncLabel();
      window.dispatchEvent(new Event('themechange'));
    });
    document.body.appendChild(btn);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', createFab);
  } else {
    createFab();
  }
})();
