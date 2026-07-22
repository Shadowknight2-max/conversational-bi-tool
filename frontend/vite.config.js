import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // VITE_API_URL is set in Vercel environment variables to point to Railway backend
  // Falls back to localhost for local development
})

