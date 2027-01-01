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
  let opener, media, zoom = 1;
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
  function preview(trigger, url, label) {
    if (dialog.open) return;
    opener = trigger;
    const video = /\.mp4(?:[?#]|$)/i.test(url);
    for (const v of players) {
      if (!v.paused) resume.add(v);
      v.pause();
    }
    title.textContent = label;
    for (const b of [less, fit, more]) b.hidden = video;
    media = document.createElement(video ? 'video' : 'img');
    const item = media;
    if (video) {
      item.controls = item.playsInline = item.loop = true;
      item.muted = true;
      item.setAttribute('aria-label', label);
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
    if (video) play(item);
  }
  dialog.addEventListener('click', e => {
    if (e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
  dialog.addEventListener('close', () => {
    if (media instanceof HTMLVideoElement) {
      media.pause();
      media.removeAttribute('src');
      media.load();
    }
    stage.replaceChildren();
    media = null;
    opener?.focus({preventScroll:true});
    for (const v of resume) if (v.getBoundingClientRect().bottom > 0 && v.getBoundingClientRect().top < innerHeight) play(v);
    resume.clear();
  });
  window.addEventListener('resize', () => { if (dialog.open && media instanceof HTMLImageElement) resize(1); });

  // Playback starts on user input. Scrolling back never restarts a paused clip.
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const v = entry.target;
      if (!entry.isIntersecting && document.fullscreenElement !== v) v.pause();
    }
  });

  // Add reference photos and leave playback and fullscreen to the native controls.
  const groups = [...article.querySelectorAll('p')].filter(p => p.querySelector('video'));
  for (const group of groups) {
    const grid = document.createElement('div');
    grid.className = 'gallery';
    for (const video of group.querySelectorAll('video')) {
      const key = video.getAttribute('src').split('/').pop().slice(0, -4);
      const fallback = video.nextElementSibling;
      const name = clips[key] || key;
      const garment = key.split('-')[0];
      const figure = document.createElement('figure');
      figure.className = 'comparison';
      figure.innerHTML = '<span>Reference</span><span>LHM-1B</span><span>Forwardrobe</span>' +
        '<a class="reference"><img loading="lazy" width="720" height="940" alt=""></a>';
      figure.append(video);
      const photo = figure.querySelector('.reference');
      photo.href = 'demo/images/'+garment+'.png';
      photo.title = 'View reference image';
      photo.setAttribute('aria-label', 'View reference image for '+name);
      photo.querySelector('img').src = photo.href;
      function showFallback() {
        if (!fallback?.matches('picture')) return;
        fallback.hidden = false;
        figure.classList.remove('comparison');
        figure.replaceChildren(fallback);
        observer.unobserve(video);
        players.delete(video);
      }
      players.add(video);
      video.addEventListener('play', () => {
        for (const other of players) if (other !== video) other.pause();
      });
      observer.observe(video);
      if (video.error) showFallback();
      else video.addEventListener('error', showFallback, {once:true});
      grid.append(figure);
    }
    group.replaceWith(grid);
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
