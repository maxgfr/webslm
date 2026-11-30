import { BrowserChat } from "./browser-chat";

export default function BrowserPage() {
  return (
    <>
      <h1>In the browser</h1>
      <p>
        The model is downloaded once into the browser&apos;s private storage, then runs in a Web
        Worker: on WebGPU when the browser has an adapter, else on the CPU through WebAssembly.
      </p>
      <BrowserChat />
    </>
  );
}
