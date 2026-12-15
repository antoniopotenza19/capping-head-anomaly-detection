/** Convert FastAPI validation details to readable text without exposing HTML. */
export function apiErrorMessage(payload, fallback, {includeLocation = false} = {}) {
  const detail = Array.isArray(payload.detail)
    ? payload.detail.map(item => {
      const location = includeLocation ? `${item.loc?.join('.') || 'Configurazione'}: ` : '';
      return location + item.msg;
    }).join('; ')
    : payload.detail;
  return typeof detail === 'string' && detail ? detail : fallback;
}
