// Production build of the frontend into dist/, plus a small build-identity marker.
import {build} from 'vite';
import {writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
const root=fileURLToPath(new URL('..',import.meta.url));
await build({root});
writeFileSync(join(root,'dist','.plant-build.json'),JSON.stringify({mode:'full-product',presentation:'results-redesign'}));
