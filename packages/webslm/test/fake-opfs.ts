/** An in-memory Origin Private File System with the API surface the OPFS store uses. */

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

class FakeFile implements FileHandle {
  readonly kind = "file";
  data = new Uint8Array(0);
  locked = false;
  constructor(
    readonly name: string,
    private readonly mode: "sync" | "writable",
  ) {
    if (mode === "writable") delete (this as Partial<FakeFile>).createSyncAccessHandle;
    else delete (this as Partial<FakeFile>).createWritable;
  }

  async getFile(): Promise<Blob> {
    return new Blob([this.data.slice()]);
  }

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
    return {
      write: async (chunk) => {
        const needed = position + chunk.length;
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
  ) {}

  async getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<DirectoryHandle> {
    const child = this.children.get(name);
    if (child instanceof FakeDirectory) return child;
    if (child !== undefined) throw domError("TypeMismatchError", `${name} is a file`);
    if (options?.create !== true) throw domError("NotFoundError", `${name} not found`);
    const dir = new FakeDirectory(name, this.mode);
    this.children.set(name, dir);
    return dir;
  }

  async getFileHandle(name: string, options?: { create?: boolean }): Promise<FileHandle> {
    const child = this.children.get(name);
    if (child instanceof FakeFile) return child;
    if (child !== undefined) throw domError("TypeMismatchError", `${name} is a directory`);
    if (options?.create !== true) throw domError("NotFoundError", `${name} not found`);
    const file = new FakeFile(name, this.mode);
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
