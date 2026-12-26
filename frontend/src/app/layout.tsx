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
  title: "AiDance Studio — Biomechanical Dance Coaching",
  description:
    "Precision reference-vs-student dance comparison, DTW temporal alignment, joint kinematics, and synchronized coaching review.",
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
