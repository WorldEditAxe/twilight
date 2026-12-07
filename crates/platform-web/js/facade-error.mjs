/** A GL error raised by the engine under `throwOnError` (as the TypeScript engine's `GLError`). */
export class GLError extends Error {
  /** @param {number} code the GL error code (GL_INVALID_ENUM = 0x500 ...) */
  constructor(code, message) {
    super(message);
    this.name = 'GLError';
    this.code = code;
  }
}
