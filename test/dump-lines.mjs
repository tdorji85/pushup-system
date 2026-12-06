import fs from 'node:fs';
const s = fs.readFileSync(process.argv[2], 'utf8');
const a = Number(process.argv[3] || 1), b = Number(process.argv[4] || 80);
const L = s.split('\n');
for (let i = a - 1; i < b && i < L.length; i++) {
  console.log(String(i + 1).padStart(3), '|', JSON.stringify(L[i]));
}
