/** Images and videos of a conversation, as the engine receives them. */

import { describe, expect, it } from "vitest";

import { hasMedia, messageParts, prepareMessages, sampleTimes, wireMessage } from "../src/media.js";
import { Model } from "../src/models.js";
import type { Request } from "../src/protocol.js";
import type { ChatInputMessage, ChatMessage, ContentPart, ImageInput, VideoInput } from "../src/types.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

const pixel = (r: number, g: number, b: number) => ({ data: Uint8Array.from([r, g, b]), width: 1, height: 1, channels: 3 as const });

describe("wireMessage", () => {
  it("keeps placeholders in order and collects the media", () => {
    const media: Parameters<typeof wireMessage>[1] = [];
    const image = pixel(1, 2, 3);
    const video = { frames: [image], fps: 1 };
    const wire = wireMessage(
      {
        role: "user",
        content: [
          { type: "image", image },
          { type: "text", text: "and" },
          { type: "video", video },
        ],
      },
      media,
    );
    expect(wire).toEqual({ role: "user", content: [{ type: "image" }, { type: "text", text: "and" }, { type: "video" }] });
    expect(media).toEqual([
      { type: "image", image },
      { type: "video", video },
    ]);
  });

  it("joins text-only parts into a string", () => {
    const wire = wireMessage(
      {
        role: "user",
        content: [
          { type: "text", text: "a" },
          { type: "text", text: "b" },
        ],
      },
      [],
    );
    expect(wire).toEqual({ role: "user", content: "ab" });
  });

  it("refuses malformed parts", () => {
    const bad = (content: unknown) => () => wireMessage({ role: "user", content } as ChatInputMessage, []);
    expect(bad([{ type: "audio" }])).toThrow(/unsupported content part type "audio"/);
    expect(bad([{ type: "image" }])).toThrow(/needs an `image`/);
    expect(bad([{ type: "text", text: 1 }])).toThrow(/string `text`/);
    expect(bad(42)).toThrow(/string or an array/);
  });

  it("places a message's media before its text", () => {
    const media: Parameters<typeof wireMessage>[1] = [];
    const image = pixel(1, 2, 3);
    const message: ChatMessage = { role: "user", content: "What is this?", media: [{ type: "image", image }] };
    expect(wireMessage(message, media)).toEqual({
      role: "user",
      content: [{ type: "image" }, { type: "text", text: "What is this?" }],
    });
    expect(media).toEqual([{ type: "image", image }]);
    expect(messageParts({ role: "user", content: "", media: [{ type: "image", image }] })).toEqual([
      { type: "image", image },
    ]);
    expect(wireMessage({ role: "user", content: "hi", media: [] }, [])).toEqual({ role: "user", content: "hi" });
    const textInMedia = { role: "user", content: "hi", media: [{ type: "text", text: "x" }] } as unknown as ChatMessage;
    expect(() => wireMessage(textInMedia, [])).toThrow(/image and video parts only/);
  });

  it("tells whether a conversation has media", () => {
    expect(hasMedia([{ role: "user", content: "hi" }])).toBe(false);
    expect(hasMedia([{ role: "user", content: [{ type: "image", image: pixel(0, 0, 0) }] }])).toBe(true);
    expect(hasMedia([{ role: "user", content: "hi", media: [{ type: "image", image: pixel(0, 0, 0) }] }])).toBe(true);
  });
});

describe("sampleTimes", () => {
  it("samples fps frames per second, at most maxFrames, spread evenly", () => {
    expect(sampleTimes(4, 2, 32)).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]);
    expect(sampleTimes(100, 2, 4)).toEqual([0, 25, 50, 75]);
    expect(sampleTimes(0.1, 2, 32)).toEqual([0]);
    expect(sampleTimes(0, 2, 32)).toEqual([0]);
  });
});

describe("prepareMessages", () => {
  it("sends nothing more for text", async () => {
    expect(await prepareMessages([{ role: "user", content: "hi" }])).toEqual({
      messages: [{ role: "user", content: "hi" }],
    });
  });

  it("turns raw pixels into RGBA and concatenates them", async () => {
    const gray = { data: Uint8Array.from([7, 9]), width: 2, height: 1, channels: 1 as const };
    const rgba = { data: new Uint8ClampedArray([1, 2, 3, 4]), width: 1, height: 1 };
    const { messages, media } = await prepareMessages([
      { role: "user", content: [{ type: "image", image: pixel(10, 20, 30) }, { type: "text", text: "x" }] },
      { role: "assistant", content: "y" },
      { role: "user", content: [{ type: "image", image: gray }, { type: "image", image: rgba }] },
    ]);
    expect(messages).toEqual([
      { role: "user", content: [{ type: "image" }, { type: "text", text: "x" }] },
      { role: "assistant", content: "y" },
      { role: "user", content: [{ type: "image" }, { type: "image" }] },
    ]);
    expect(JSON.parse(media?.meta ?? "")).toEqual([
      { kind: "image", encoding: "rgba", width: 1, height: 1, byteLength: 4 },
      { kind: "image", encoding: "rgba", width: 2, height: 1, byteLength: 8 },
      { kind: "image", encoding: "rgba", width: 1, height: 1, byteLength: 4 },
    ]);
    expect([...(media?.data ?? [])]).toEqual([10, 20, 30, 255, 7, 7, 7, 255, 9, 9, 9, 255, 1, 2, 3, 4]);
  });

  it("passes image files on when it cannot decode them (Node)", async () => {
    const { media } = await prepareMessages([
      { role: "user", content: [{ type: "image", image: Uint8Array.from([1, 2, 3]) }] },
    ]);
    expect(JSON.parse(media?.meta ?? "")).toEqual([{ kind: "image", encoding: "file", byteLength: 3 }]);
  });

  it("describes sampled frames with their timestamps", async () => {
    const video: VideoInput = { frames: [pixel(1, 1, 1), pixel(2, 2, 2), pixel(3, 3, 3)], fps: 2 };
    const { media } = await prepareMessages([{ role: "user", content: [{ type: "video", video }] }]);
    expect(JSON.parse(media?.meta ?? "")).toEqual([
      { kind: "video", encoding: "rgba", width: 1, height: 1, timestamps: [0, 0.5, 1], duration: 1.5, byteLength: 12 },
    ]);
    const files: VideoInput = { frames: [Uint8Array.from([1]), Uint8Array.from([2, 3])], timestamps: [0, 4] };
    const second = await prepareMessages([{ role: "user", content: [{ type: "video", video: files }] }]);
    expect(JSON.parse(second.media?.meta ?? "")).toEqual([
      { kind: "video", encoding: "file", frameByteLengths: [1, 2], timestamps: [0, 4], byteLength: 3 },
    ]);
  });

  it("refuses inconsistent images and videos", async () => {
    const run = (content: readonly ContentPart[]) => prepareMessages([{ role: "user", content }]);
    await expect(run([{ type: "image", image: { data: new Uint8Array(5), width: 1, height: 1 } }])).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
    const sizes: VideoInput = { frames: [pixel(0, 0, 0), { data: new Uint8Array(8), width: 2, height: 1 }] };
    await expect(run([{ type: "video", video: sizes }])).rejects.toThrow(/same size/);
    const mixed: VideoInput = { frames: [pixel(0, 0, 0), Uint8Array.from([1])] };
    await expect(run([{ type: "video", video: mixed }])).rejects.toThrow(/all pixels or all image files/);
    await expect(run([{ type: "video", video: { frames: [] } }])).rejects.toThrow(/at least one frame/);
    await expect(run([{ type: "video", video: "clip.mp4" }])).rejects.toThrow(/in browsers/);
    await expect(run([{ type: "image", image: 42 as unknown as ImageInput }])).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
  });
});

describe("Model.chat with media", () => {
  function model(vision: { images: boolean; videos: boolean } | undefined) {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type !== "chat") return;
      send({ type: "delta", id: request.id, text: "ok", token: 1 });
      send({ type: "result", id: request.id, value: summary("ok", "stop") });
    });
    return { model: new Model(client, 1, { ...INFO, ...(vision === undefined ? {} : { vision }) }), sent };
  }
  const withImage: ChatInputMessage[] = [
    { role: "user", content: [{ type: "image", image: pixel(1, 2, 3) }, { type: "text", text: "What is this?" }] },
  ];

  it("sends the pixels with the request", async () => {
    const { model: m, sent } = model({ images: true, videos: false });
    expect(await m.generate(withImage)).toBe("ok");
    const request = sent.find((r): r is Extract<Request, { type: "chat" }> => r.type === "chat");
    expect(request?.messages).toEqual([{ role: "user", content: [{ type: "image" }, { type: "text", text: "What is this?" }] }]);
    expect([...(request?.media?.data ?? [])]).toEqual([1, 2, 3, 255]);
  });

  it("sends the media of a message's `media` field", async () => {
    const { model: m, sent } = model({ images: true, videos: false });
    const message: ChatMessage = { role: "user", content: "Hi", media: [{ type: "image", image: pixel(4, 5, 6) }] };
    expect(await m.generate([message])).toBe("ok");
    const request = sent.find((r): r is Extract<Request, { type: "chat" }> => r.type === "chat");
    expect(request?.messages).toEqual([{ role: "user", content: [{ type: "image" }, { type: "text", text: "Hi" }] }]);
    expect([...(request?.media?.data ?? [])]).toEqual([4, 5, 6, 255]);
    expect(() => model(undefined).model.chat([message])).toThrow(/does not take images/);
  });

  it("refuses media the model does not take", () => {
    expect(() => model(undefined).model.chat(withImage)).toThrow(/does not take images/);
    const video: ChatInputMessage[] = [{ role: "user", content: [{ type: "video", video: { frames: [pixel(0, 0, 0)] } }] }];
    expect(() => model({ images: true, videos: false }).model.chat(video)).toThrow(/does not take videos/);
  });
});
