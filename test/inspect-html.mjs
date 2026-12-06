import fs from 'node:fs';
const file = process.argv[2];
const s = fs.readFileSync(file, 'utf8');
const L = s.split(/\r?\n/);
console.log('bytes', s.length, '| CRLF', s.includes('\r\n'), '| lines', L.length);
const dq = (t) => (t.match(/"/g) || []).length;
console.log('double quotes total', dq(s), '(odd => unterminated)');
console.log('comment opens', (s.match(/<!--/g) || []).length, '| closes', (s.match(/-->/g) || []).length);
console.log('\n--- suspicious lines ---');
L.forEach((l, i) => {
  const evenQuotes = dq(l) % 2 === 0;
  const endsWithAttr = /=$/.test(l.trimEnd());
  const hasOpenComment = l.includes('<!--') && !l.includes('-->');
  if (!evenQuotes || endsWithAttr || hasOpenComment) {
    console.log(String(i + 1).padStart(3), '|', JSON.stringify(l));
  }
});
