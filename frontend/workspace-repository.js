/** Local operator transport. Inference is explicit; no experiment or training endpoint. */
import {apiErrorMessage} from './http-errors.js';

export class WorkspaceRepository {
  /** Bind the local operator API and transport. */
  constructor(base='/api/product/workspace', transport=globalThis.fetch.bind(globalThis)) {
    this.base=base;
    this.transport=transport;
    this.session=null;
  }
  /** Obtain local capabilities and send one token-authenticated request. */
  async request(path, {method='GET', body}={}) {
    if (!this.session) {
      const response=await this.transport(`${this.base}/capabilities`);
      const payload=await response.json();
      if (!response.ok) throw new Error('La gestione del modello finale richiede l’avvio locale con npm start. Verifica che il backend sia disponibile.');
      this.session=payload;
    }
    const response=await this.transport(`${this.base}${path}`, {
      method, headers:{'Content-Type':'application/json','X-PLANT-Workspace-Token':this.session.token},
      ...(body===undefined?{}:{body:JSON.stringify(body)}),
    });
    const payload=await response.json();
    if (!response.ok) {
      if (response.status===403) this.session=null;
      throw new Error(apiErrorMessage(payload,
        'Operazione non completata. Ricaricare e verificare le cartelle.', {includeLocation:true}));
    }
    return payload;
  }
}
