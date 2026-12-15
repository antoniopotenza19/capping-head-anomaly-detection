// HTML escaping and the shared cursor that keeps several saved-series charts in sync.
import {sourceIso} from './results-state.js';
/** Escape a value for HTML; empty values become N/D. */
export const esc=v=>String(v??'N/D').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
/** Synchronise the cursor across charts and open a window when its time is clicked. */
export function attachCharts(root,onWindow){
  const svgs=[...root.querySelectorAll('[data-sync-chart]')];
  const readout=root.querySelector('#shared-cursor');
  const coordinate=(svg,event)=>{const b=svg.getBoundingClientRect(),v=svg.viewBox.baseVal;return (event.clientX-b.left)/b.width*v.width;};
  const at=(svg,x)=>{const left=+svg.dataset.plotLeft,right=+svg.dataset.plotRight;const lo=Date.parse(svg.dataset.domainStart),hi=Date.parse(svg.dataset.domainEnd);return lo+Math.max(0,Math.min(1,(x-left)/(right-left)))*(hi-lo);};
  function sync(svg,x){const time=at(svg,x);for(const other of svgs){const lo=Date.parse(other.dataset.domainStart),hi=Date.parse(other.dataset.domainEnd),left=+other.dataset.plotLeft,right=+other.dataset.plotRight;const pos=left+(time-lo)/(hi-lo)*(right-left);const line=other.querySelector('.technician-cursor');line?.setAttribute('x1',pos);line?.setAttribute('x2',pos);line?.setAttribute('visibility',time>=lo&&time<=hi?'visible':'hidden');}
    if(readout)readout.textContent=`Cursor condiviso: ${sourceIso(time)} · orologio sorgente`;
  }
  for(const svg of svgs){
    svg.addEventListener('pointermove',ev=>sync(svg,coordinate(svg,ev)));
    svg.querySelectorAll('[data-point-readout]').forEach(p=>{const show=()=>{sync(svg,Number(p.getAttribute('cx')));const text=p.dataset.pointReadout;const box=svg.closest('figure').querySelector('[data-point-readout-target]');if(box)box.textContent=text;};p.addEventListener('focus',show);p.addEventListener('pointerenter',show);p.addEventListener('click',()=>onWindow(p.dataset.syncTime));});
  }
  root.querySelectorAll('[data-window-time]').forEach(el=>el.addEventListener('click',()=>onWindow(el.dataset.windowTime)));
}
