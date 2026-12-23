/**
 * An in-memory Origin Private File System with the API surface the OPFS
 * store uses. Two `OpfsStore`s over one `FakeDirectory` stand for two tabs
 * of one origin.
 */

import type {
  DirectoryHandle,
  FileHandle,
  SyncAccessHandle,
  WritableFileStream,
} from "../src/cache/opfs.js";

function domError(name: string, message: string): Error {
  const error = new Error(message);
  error.name = name;
  return error;
}

/** How a fake OPFS behaves. */
export interface FakeOpfsOptions {
  /** Whether handles have `move` (Chromium), default false. */
  readonly move?: boolean;
  /** Clock of the files' `lastModified`, default `Date.now`. */
  readonly clock?: () => number;
  /** Largest file a writable stream can write, no limit by default. */
  readonly quota?: number;
}

class FakeFile implements FileHandle {
  readonly kind = "file";
  #data: Uint8Array = new Uint8Array(0);
  lastModified: number;
  locked = false;
  constructor(
    public name: string,
    public parent: FakeDirectory,
    private readonly mode: "sync" | "writable",
    private readonly options: FakeOpfsOptions,
  ) {
    this.lastModified = this.#time();
    if (mode === "writable") delete (this as Partial<FakeFile>).createSyncAccessHandle;
    else delete (this as Partial<FakeFile>).createWritable;
    if (options.move !== true) delete (this as Partial<FakeFile>).move;
  }

  #time(): number {
    return (this.options.clock ?? Date.now)();
  }

  get data(): Uint8Array {
    return this.#data;
  }

  set data(data: Uint8Array) {
    this.#data = data;
    this.lastModified = this.#time();
  }

  async getFile(): Promise<Blob & { lastModified: number }> {
    return new File([this.data.slice()], this.name, { lastModified: this.lastModified });
  }

  move? = async (destination: DirectoryHandle, name: string): Promise<void> => {
    if (this.parent.children.get(this.name) !== this) throw domError("NotFoundError", `${this.name} not found`);
    if (this.locked) throw domError("NoModificationAllowedError", "locked");
    const target = destination as FakeDirectory;
    if (target.children.get(name) instanceof FakeDirectory) throw domError("TypeMismatchError", `${name} is a directory`);
    this.parent.children.delete(this.name);
    target.children.set(name, this);
    this.parent = target;
    this.name = name;
  };

  createSyncAccessHandle? = async (): Promise<SyncAccessHandle> => {
    if (this.locked) throw domError("NoModificationAllowedError", "locked");
    this.locked = true;
    return {
      write: (buffer, options) => {
        const at = options?.at ?? this.data.length;
        const needed = at + buffer.length;
        if (needed > this.data.length) {
          const grown = new Uint8Array(needed);
          grown.set(this.data);
          this.data = grown;
        }
        this.data.set(buffer, at);
        this.lastModified = this.#time();
        return buffer.length;
      },
      truncate: (size) => {
        const next = new Uint8Array(size);
        next.set(this.data.subarray(0, size));
        this.data = next;
      },
      getSize: () => this.data.length,
      flush: () => {},
      close: () => {
        this.locked = false;
      },
    };
  };

  createWritable? = async (options?: { keepExistingData?: boolean }): Promise<WritableFileStream> => {
    // Writes go to a swap copy, committed on close (like browsers do).
    let swap = options?.keepExistingData === true ? this.data.slice() : new Uint8Array(0);
    let position = 0;
    // A stream that failed stays so, and commits nothing.
    let failure: Error | undefined;
    return {
      write: async (chunk) => {
        const needed = position + chunk.length;
        if (needed > (this.options.quota ?? Number.POSITIVE_INFINITY)) {
          failure = domError("QuotaExceededError", "no space left");
        }
        if (failure !== undefined) throw failure;
        if (needed > swap.length) {
          const grown = new Uint8Array(needed);
          grown.set(swap);
          swap = grown;
        }
        swap.set(chunk, position);
        position += chunk.length;
      },
      seek: async (p) => {
        position = p;
      },
      truncate: async (size) => {
        const next = new Uint8Array(size);
        next.set(swap.subarray(0, size));
        swap = next;
      },
      close: async () => {
        if (failure !== undefined) throw failure;
        this.data = swap;
      },
    };
  };
}

export class FakeDirectory implements DirectoryHandle {
  readonly kind = "directory";
  readonly children = new Map<string, FakeDirectory | FakeFile>();
  constructor(
    readonly name: string,
    private readonly mode: "sync" | "writable" = "sync",
    private readonly options: FakeOpfsOptions = {},
  ) {
    if (options.move !== true) delete (this as Partial<FakeDirectory>).move;
  }

  /** Only tested for presence: the store moves files. */
  move? = async (): Promise<void> => {
    throw domError("NotSupportedError", "directories are not moved here");
  };

  async getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<DirectoryHandle> {
    const child = this.children.get(name);
    if (child instanceof FakeDirectory) return child;
    if (child !== undefined) throw domError("TypeMismatchError", `${name} is a file`);
    if (options?.create !== true) throw domError("NotFoundError", `${name} not found`);
    const dir = new FakeDirectory(name, this.mode, this.options);
    this.children.set(name, dir);
    return dir;
  }

  async getFileHandle(name: string, options?: { create?: boolean }): Promise<FileHandle> {
    const child = this.children.get(name);
    if (child instanceof FakeFile) return child;
    if (child !== undefined) throw domError("TypeMismatchError", `${name} is a directory`);
    if (options?.create !== true) throw domError("NotFoundError", `${name} not found`);
    const file = new FakeFile(name, this, this.mode, this.options);
    this.children.set(name, file);
    return file;
  }

  async removeEntry(name: string, options?: { recursive?: boolean }): Promise<void> {
    const child = this.children.get(name);
    if (child === undefined) throw domError("NotFoundError", `${name} not found`);
    if (child instanceof FakeDirectory && child.children.size > 0 && options?.recursive !== true) {
      throw domError("InvalidModificationError", "not empty");
    }
    this.children.delete(name);
  }

  async *entries(): AsyncIterable<[string, DirectoryHandle | FileHandle]> {
    for (const entry of [...this.children]) yield entry;
  }
}
