// Fails when any GLB has a glTF Validator error or warning (infos and hints are allowed).
import validator from 'gltf-validator';
import fs from 'fs';

let failed = false;
for (const file of process.argv.slice(2)) {
  const report = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)));
  const { numErrors, numWarnings } = report.issues;
  console.log(`${file}: ${numErrors} errors, ${numWarnings} warnings`);
  for (const m of report.issues.messages) {
    if (m.severity <= 1) console.log(`  ${m.code} ${m.pointer ?? ''} ${m.message}`);
  }
  if (numErrors > 0 || numWarnings > 0) failed = true;
}
if (process.argv.length <= 2) {
  console.log('no GLB files given');
  failed = true;
}
process.exit(failed ? 1 : 0);
