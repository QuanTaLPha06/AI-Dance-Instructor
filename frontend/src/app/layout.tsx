import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL("https://aidance-studio.vercel.app"),
  title: "AiDance Studio — Universal 30s Choreography Coach",
  description:
    "Upload any choreographer clip and your own take. Get Side-by-Side and Overlap videos with 4-color checkpoints, Qwen AI pose corrections, and song-by-song progress memory.",
  icons: {
    icon: [
      { url: "/favicon.ico?v=2", sizes: "any" },
      { url: "/brand/aidance-logo.png?v=2", type: "image/png", sizes: "512x512" },
    ],
    shortcut: "/favicon.ico?v=2",
    apple: "/apple-icon.png?v=2",
  },
  openGraph: {
    title: "AiDance Studio — Universal 30s Choreography Coach",
    description:
      "Master any 30-second choreography, beat by beat, with 4-color checkpoints, verified AI pose corrections, and routine memory.",
    images: ["/brand/aidance-logo.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-[#F7F6F3] text-[#141619] font-sans selection:bg-[#F7EBE7] selection:text-[#141619]">
        {children}
      </body>
    </html>
  );
}
