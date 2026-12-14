/* Thanh dieu huong + trang thai xe + toast dung chung cho moi trang.
   Moi trang khai bao <body data-page="home|dashboard|map|camera"> va co <div id="appbar"></div>. */
(function () {
  const ICON = {
    logo: '<path d="M5 17h14M6 17l1.4-5.2A2 2 0 0 1 9.3 10h5.4a2 2 0 0 1 1.9 1.8L18 17M7 17v2M17 17v2"/><circle cx="8.5" cy="14" r=".6"/><circle cx="15.5" cy="14" r=".6"/>',
    home: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    dashboard: '<path d="M4 19a8 8 0 1 1 16 0"/><path d="M12 19l4-6"/><circle cx="12" cy="19" r="1"/>',
    map: '<path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2zM9 4v14M15 6v14"/>',
    camera: '<path d="M4 8h3l1.5-2h7L17 8h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.5"/>',
  };
  const svg = n => `<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICON[n]}</svg>`;
  const PAGES = [['home', '/', 'Điều khiển'], ['dashboard', '/dashboard', 'Dashboard'], ['map', '/map', 'Bản đồ'], ['camera', '/camera', 'Camera']];

  const cur = document.body.dataset.page;
  const bar = document.getElementById('appbar');
  if (bar) {
    bar.className = 'appbar';
    bar.innerHTML = `<a class="brand" href="/"><span class="brand-logo">${svg('logo')}</span><span>Xe Tự Hành<small>AI · Giọng nói · Camera</small></span></a>
      <nav class="tabs-nav">${PAGES.map(([id, href, label]) => `<a href="${href}" class="${id === cur ? 'cur' : ''}" ${id === cur ? 'aria-current="page"' : ''}>${svg(id)}<span>${label}</span></a>`).join('')}</nav>
      <div class="status-pill" id="carPill"><i></i><span>Đang kiểm tra…</span></div>`;
  }

  async function pollStatus() {
    const pill = document.getElementById('carPill'); if (!pill) return;
    try {
      const d = await (await fetch('/api/telemetry')).json();
      const on = !!(d.car && d.car.online);
      pill.className = 'status-pill ' + (on ? 'on' : 'off');
      pill.lastChild.textContent = on ? `Xe online · ${d.esp32_ip}` : 'Xe offline';
      pill.title = on ? 'Server đang nói chuyện được với ESP32' : `Server không kết nối được ESP32 (${d.esp32_ip || 'chưa nhập IP'})`;
    } catch {
      pill.className = 'status-pill off'; pill.lastChild.textContent = 'Mất kết nối server';
    }
  }
  pollStatus(); setInterval(pollStatus, 3000);

  let box = null;
  window.toast = function (msg, kind) {
    if (!box) { box = document.createElement('div'); box.id = 'toasts'; document.body.appendChild(box); }
    const t = document.createElement('div'); t.className = 'toast ' + (kind || ''); t.textContent = msg; box.appendChild(t);
    setTimeout(() => t.remove(), 4200);
  };
})();
