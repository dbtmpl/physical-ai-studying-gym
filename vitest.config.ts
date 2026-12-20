import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts", "conformance/__tests__/**/*.test.ts"],
    exclude: ["node_modules/**", "dist/**", "e2e/**", "conformance/.venv/**"]
  }
});
