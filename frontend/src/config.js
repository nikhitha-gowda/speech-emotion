const configuredApiUrl = import.meta.env.VITE_API_BASE_URL?.trim()

export const API_BASE_URL = configuredApiUrl
  ? configuredApiUrl.replace(/\/+$/, '')
  : ''

export const API_CONFIGURATION_ERROR =
  import.meta.env.PROD && !API_BASE_URL
    ? 'Backend URL is not configured for this deployment. Set VITE_API_BASE_URL to your public FastAPI URL and redeploy.'
    : ''
