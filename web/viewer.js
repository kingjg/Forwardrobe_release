(() => {
  'use strict';
  const article = document.querySelector('article');
  const bib = article.querySelector('code.language-bibtex');
  if (bib) {
    const button = document.createElement('button');
    button.className = 'copy-bib';
    button.textContent = 'Copy BibTeX';
    button.setAttribute('aria-live', 'polite');
    let reset;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(bib.textContent.trim() + '\n');
        button.textContent = 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bib);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = 'Selected · Copy manually';
      }
      clearTimeout(reset);
      reset = setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 2200);
    });
    article.querySelector('#citation').append(button);
  }
  const icons = {
    expand: 'M14 4h6v6 M20 4l-7 7 M10 20H4v-6 M4 20l7-7',
    restore: 'M20 10h-6V4 M14 10l7-7 M4 14h6v6 M10 14l-7 7',
    close: 'M5 5l14 14 M19 5L5 19', plus: 'M4 12h16 M12 4v16',
    minus: 'M4 12h16', fit: 'M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5 M8 9h8v6H8z'
  };
  function icon(name) {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
  }
  const clips = {
    'floral-taiji': 'Taiji · Floral dress',
    'marine-mimo1': 'MIMO 1 · Blue striped hem',
    'garden-taiji': 'Taiji · Botanical print',
    'rose-mimo6': 'MIMO 6 · Rose gown',
    'iris-mimo1': 'MIMO 1 · Blue floral',
    'blush-mimo1': 'MIMO 1 · Blush print gown',
    'bands-mimo1': 'MIMO 1 · Black and white striped hem'
  };
  const dialog = document.createElement('dialog');
  dialog.setAttribute('aria-labelledby','media-title');
  dialog.innerHTML = '<div class="tools"><strong id="media-title"></strong></div><div class="stage"></div>';
  document.body.append(dialog);
  const tools = dialog.querySelector('.tools');
  const stage = dialog.querySelector('.stage');
  const title = tools.querySelector('strong');
  function control(parent, name, label, action, text = '') {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = label;
    button.setAttribute('aria-label', label);
    button.innerHTML = icon(name) + (text ? '<span>'+text+'</span>' : '');
    button.addEventListener('click', action);
    parent.append(button);
    return button;
  }
  let opener, inline, media, zoom = 1;
  const less = control(tools, 'minus','Zoom out', () => resize(zoom / 1.5));
  const fit = control(tools, 'fit','Fit image', () => resize(1));
  const more = control(tools, 'plus','Zoom in', () => resize(zoom * 1.5));
  const size = control(tools, 'expand','Maximize', () => maximize(!dialog.classList.contains('maximized')));
  const close = control(tools, 'close','Close preview', () => dialog.close(), 'Close');
  close.className = 'close';
  close.autofocus = true;

  function maximize(wide) {
    dialog.classList.toggle('maximized', wide);
    size.innerHTML = icon(wide ? 'restore' : 'expand');
    size.title = wide ? 'Restore' : 'Maximize';
    size.setAttribute('aria-label',size.title);
    if (media instanceof HTMLImageElement) resize(1);
  }
  function resize(factor) {
    if (!(media instanceof HTMLImageElement) || !media.naturalWidth) return;
    const cx = (stage.scrollLeft + stage.clientWidth / 2) / (stage.scrollWidth || 1);
    const cy = (stage.scrollTop + stage.clientHeight / 2) / (stage.scrollHeight || 1);
    zoom = Math.min(5, Math.max(1, factor));
    media.classList.remove('zoomed');
    media.style.width = '';
    const base = Math.min(stage.clientWidth, media.clientHeight * media.naturalWidth / media.naturalHeight);
    if (zoom > 1) {
      media.classList.add('zoomed');
      media.style.width = Math.round(base * zoom) + 'px';
    }
    stage.scrollLeft = cx * stage.scrollWidth - stage.clientWidth / 2;
    stage.scrollTop = cy * stage.scrollHeight - stage.clientHeight / 2;
    less.disabled = fit.disabled = zoom <= 1;
    more.disabled = zoom >= 5;
  }

  const players = new Set();
  const resume = new Set();
  function play(video) { video.play().catch(() => {}); }
  function preview(trigger, url, label, player = null) {
    if (dialog.open) return;
    opener = trigger;
    inline = player;
    const video = /\.mp4(?:[?#]|$)/i.test(url);
    const start = player ? player.currentTime : 0;
    const shouldPlay = !player || !player.paused;
    for (const v of players) {
      if (!v.paused && v !== player) resume.add(v);
      v.pause();
    }
    title.textContent = label;
    for (const b of [less, fit, more]) b.hidden = video;
    media = document.createElement(video ? 'video' : 'img');
    const item = media;
    if (video) {
      item.controls = item.playsInline = item.loop = true;
      item.muted = player ? player.muted : true;
      item.playbackRate = player ? player.playbackRate : 1;
      item.setAttribute('aria-label', label);
      if (start) item.onloadedmetadata = () => { item.currentTime = start; };
    } else {
      item.alt = label;
      item.onload = () => { if (media === item) resize(1); };
      item.onclick = () => resize(zoom > 1 ? 1 : 2);
    }
    item.onerror = () => {
      if (media === item && dialog.open) title.textContent = 'Unable to load ' + label;
    };
    stage.replaceChildren(item);
    maximize(false);
    dialog.showModal();
    item.src = url;
    if (video && shouldPlay) play(item);
  }
  dialog.addEventListener('click', e => {
    if (e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
  dialog.addEventListener('close', () => {
    if (media instanceof HTMLVideoElement) {
      const wasPlaying = !media.paused;
      media.pause();
      if (inline && media.readyState > 0) {
        if (wasPlaying) resume.add(inline);
        inline.currentTime = media.currentTime;
        inline.playbackRate = media.playbackRate;
        inline.muted = media.muted;
      }
      media.removeAttribute('src');
      media.load();
    }
    stage.replaceChildren();
    media = inline = null;
    opener?.focus({preventScroll:true});
    for (const v of resume) if (v.getBoundingClientRect().bottom > 0 && v.getBoundingClientRect().top < innerHeight) play(v);
    resume.clear();
  });
  window.addEventListener('resize', () => { if (dialog.open && media instanceof HTMLImageElement) resize(1); });

  // Start comparisons only when visible. Respect a manual pause, including after a close.
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const auto = new WeakSet();
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const v = entry.target;
      if (entry.intersectionRatio >= .25) {
        if (auto.has(v) && !dialog.open && !reducedMotion.matches) { auto.delete(v); play(v); }
      } else if (!v.paused && document.fullscreenElement !== v) {
        auto.add(v);
        v.pause();
      }
    }
  }, {threshold:[0, .25]});

  // Keep the original WebP links in Markdown and for browsers without scripting.
  const groups = [...article.querySelectorAll('p')].filter(p => p.querySelector('a[href$=".mp4"] img'));
  for (const group of groups) {
    const grid = document.createElement('div');
    grid.className = 'gallery';
    for (const link of group.querySelectorAll('a[href$=".mp4"]')) {
      const key = link.getAttribute('href').split('/').pop().slice(0, -4);
      const name = clips[key] || key;
      const garment = key.split('-')[0];
      const figure = document.createElement('figure');
      figure.innerHTML = '<div class="comparison">' +
        '<span>Reference</span><span>LHM-1B</span><span>Forwardrobe</span>' +
        '<a class="reference"><img loading="lazy" width="720" height="940" alt=""></a>' +
        '<video controls playsinline muted loop preload="metadata" width="2048" height="1024"></video>' +
        '</div><figcaption></figcaption>';
      const video = figure.querySelector('video');
      video.setAttribute('aria-label', name + ', LHM-1B and Forwardrobe');
      video.muted = true;
      video.src = link.getAttribute('href');
      const caption = figure.querySelector('figcaption');
      const photo = figure.querySelector('.reference');
      photo.href = 'demo/images/'+garment+'.png';
      photo.title = 'View reference image';
      photo.setAttribute('aria-label', 'View reference image for '+name);
      photo.querySelector('img').src = photo.href;
      caption.append(name);
      const open = control(caption,'expand','Enlarge '+name, () => preview(open, video.src, name, video), 'Enlarge');
      open.className = 'expand';
      video.addEventListener('error', () => {
        figure.querySelector('.comparison').replaceWith(link);
        open.remove();
        observer.unobserve(video);
        players.delete(video);
      }, {once:true});
      players.add(video);
      auto.add(video);
      observer.observe(video);
      grid.append(figure);
    }
    group.replaceWith(grid);
  }
  const note = article.querySelector('.gallery + p sub');
  if (note) {
    note.textContent = 'Select a reference image for a closer look. Use Enlarge to view a comparison at full size.';
    note.className = 'caption';
  }
  for (const link of article.querySelectorAll('a[href]')) {
    if (/\.(mp4|png|jpe?g|webp|gif|avif)(?:[?#]|$)/i.test(link.getAttribute('href'))) link.setAttribute('aria-haspopup','dialog');
  }
  article.addEventListener('click', event => {
    if (event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const link = event.target.closest('a[href]');
    if (!link) return;
    const path = link.getAttribute('href');
    if (!/\.(mp4|png|jpe?g|webp|gif|avif)(?:[?#]|$)/i.test(path)) return;
    event.preventDefault();
    const file = path.split('/').pop().split('.')[0];
    const label = path.includes('/images/') ? 'Input · '+file :
      path.includes('/motions/') ? 'Motion · '+file.replaceAll('_',' ') :
      path.includes('/results/') ? 'Output · '+link.textContent.trim() :
      clips[file] || 'Forwardrobe · Overview';
    preview(link, link.href, label);
  });
})();
