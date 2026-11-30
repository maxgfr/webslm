import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

import "./styles.css";

export const metadata: Metadata = { title: "webslm with Next.js" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <nav>
          <Link href="/">webslm + Next.js</Link>
          <Link href="/browser">In the browser</Link>
          <Link href="/server">Route handler</Link>
          <Link href="/ai-sdk">AI SDK</Link>
        </nav>
        <main>{children}</main>
      </body>
    </html>
  );
}
