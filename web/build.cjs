// Run from the repository root with Node.js 22.13+ and marked 17 installed.
// Only use this builder with the project's own trusted Markdown files.
const fs = require('node:fs');
const path = require('node:path');
const { marked } = require('marked');
const root = path.resolve(__dirname, '..');
const pages = ['README.md', 'demo/README.md',
  ...fs.readdirSync(path.join(root, 'docs')).filter(f => f.endsWith('.md')).map(f => 'docs/' + f)];

function pageName(file) {
  return file === 'README.md' ? 'index.html' : file.replace(/\.md$/, '.html');
}

// GitHub plays the uploaded comparisons. The offline viewer uses the bundled
// videos and reference photos so it keeps working without a network connection.
function localGallery(table) {
  const demos = [...table.matchAll(/data-demo="([\w-]+)" aria-label="([^"]+)"/g)];
  if (demos.length !== 3) throw new Error('Expected three comparisons per gallery');
  const players = demos.map(([, key, label], i) => {
    const video = 'demo/comparisons/'+key+'.mp4';
    const poster = 'demo/previews/'+key+'.webp';
    const photo = 'demo/images/'+key.split('-')[0]+'.png';
    for (const file of [video, poster, photo]) {
      if (!fs.existsSync(path.join(root, file))) throw new Error('Missing demo asset '+file);
    }
    return `  <video src="${video}" controls playsinline muted loop preload="metadata" width="${i ? 417 : 830}" aria-label="${label}, LHM-1B and Forwardrobe"></video>
  <picture hidden><img loading="lazy" src="${poster}" alt="${label}. From left to right, the reference photo, LHM-1B and Forwardrobe." width="${i ? '49%' : '100%'}"></picture>${i ? '' : '<br>'}`;
  });
  return ['<p align="center">', ...players, '</p>'].join('\n');
}

for (const page of pages) {
  const dir = path.posix.dirname(page);
  const prefix = dir === '.' ? '' : '../';
  const source = fs.readFileSync(path.join(root, page), 'utf8')
    .replace(/<table data-comparisons>[\s\S]*?<\/table>/g, localGallery);
  const body = marked.parse(source)
    .replace(/<h([1-6])>(.*?)<\/h\1>/g, (_, n, title) => {
      const id = title.replace(/<[^>]+>/g, '').trim().toLowerCase()
        .replace(/[^a-z0-9 -]/g, '').replaceAll(' ', '-');
      return '<h'+n+' id="'+id+'">'+title+'</h'+n+'>';
    })
    .replace(/href="([^":?#]+\.md)(#[^"]*)?"/g, (match, target, hash) => {
      const file = path.posix.normalize(path.posix.join(dir, target));
      if (!pages.includes(file)) return match;
      return 'href="'+path.posix.relative(dir, pageName(file))+(hash || '')+'"';
    })
    .replace(/<table>/g, '<div class="table-wrap"><table>')
    .replace(/<\/table>/g, '</table></div>');
  const label = page === 'README.md' ? 'README.md' : '<a href="../index.html">README.md</a> &nbsp; / &nbsp; '+page;
  const html = [
    '<!doctype html>', '<html lang="en"><head>', '<meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width, initial-scale=1">',
    '<title>Forwardrobe · '+page+'</title>',
    '<link rel="stylesheet" href="'+prefix+'web/readme.css">',
    '<script defer src="'+prefix+'web/viewer.js"></script>', '</head><body>',
    '<header><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14"/></svg><div>'+label+'</div></header>',
    '<article>', body, '</article>', '</body></html>', ''
  ].join('\n');
  fs.writeFileSync(path.join(root, pageName(page)), html);
}
