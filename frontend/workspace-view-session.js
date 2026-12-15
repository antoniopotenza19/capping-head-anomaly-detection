// Ignore responses belonging to a page that has already been replaced.
export class ViewSession {
  /** Initialize an inactive asynchronous page lifetime. */
  constructor() {
    this.version = 0;
    this.container = null;
  }

  /** Start a new view lifetime, including when the DOM container is reused. */
  begin(container) {
    this.container = container;
    return ++this.version;
  }

  /** Make every pending operation from the previous view obsolete. */
  invalidate() {
    ++this.version;
  }

  /** Tell whether an asynchronous result may still update this page. */
  active(version) {
    return version === this.version && Boolean(this.container?.isConnected);
  }

  /** Share busy-button handling and suppress stale errors across workspace views. */
  async run(version, button, operation, onError) {
    if (!this.active(version)) return;
    if (button) button.disabled = true;
    try {
      return await operation();
    } catch (error) {
      if (this.active(version)) onError(error);
    } finally {
      if (button?.isConnected && this.active(version)) button.disabled = false;
    }
  }
}
