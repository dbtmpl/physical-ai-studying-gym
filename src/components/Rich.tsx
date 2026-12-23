import React from "react";
import katex from "katex";
import { CITATIONS } from "../data/citations";
import type { Citation } from "../types/lab";

export function formatShortCiteLabel(cite: Citation): string {
  const yr = String(cite.year).slice(-2);
  const authors = cite.authors ?? "";

  if (cite.key === "occt" || authors.includes("Open Cascade SAS")) {
    return "OCCT";
  }
  if (authors.includes("Mistral AI")) {
    return `Mistral '${yr}`;
  }
  if (authors.includes("Physical Intelligence")) {
    return `PI '${yr}`;
  }
  if (authors.includes("Microsoft Research")) {
    return `MSR '${yr}`;
  }
  if (authors.includes("FACT Authors")) {
    return `FACT '${yr}`;
  }
  if (authors.includes("VLA-FAIL Authors")) {
    return `VLA-FAIL '${yr}`;
  }

  const firstAuthor = authors.split(",")[0]?.trim() ?? "";

  if (authors.includes("NVIDIA")) {
    if (!firstAuthor.includes("NVIDIA") && !/\bTeam\b/i.test(firstAuthor)) {
      const surname = extractSurname(firstAuthor);
      if (surname) return `${surname} '${yr}`;
    }
    return `NVIDIA '${yr}`;
  }

  const surname = extractSurname(firstAuthor);
  if (surname) {
    return `${surname} '${yr}`;
  }
  return cite.idLabel || cite.key;
}

function extractSurname(rawAuthor: string): string {
  const cleaned = rawAuthor
    .replace(/\(Eds?\.\)/gi, "")
    .replace(/\b(?:Jr\.?|Sr\.?|Eds?\.?)\b/gi, "")
    .trim();
  if (!cleaned) return "";
  const words = cleaned.split(/\s+/).filter(Boolean);
  for (let i = words.length - 1; i >= 0; i--) {
    const w = words[i].replace(/[.,;:]+$/, "");
    // Skip initials like "J." or "D" or "et" / "al"
    if (
      !w ||
      w.length === 1 ||
      /^(?:[A-Za-z]\.){1,4}$/.test(words[i]) ||
      /^et$/i.test(w) ||
      /^al$/i.test(w)
    ) {
      continue;
    }
    return w;
  }
  return "";
}

export interface MathBlock {
  tex: string;
  display: boolean;
}

export function extractMathBlocks(text: string): MathBlock[] {
  const blocks: MathBlock[] = [];
  if (!text) return blocks;

  // Match $$...$$ first, then $...$ (ignoring escaped \$)
  const re = /\$\$([\s\S]+?)\$\$|(?<!\\)\$([^$\n]+?)(?<!\\)\$/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m[1] !== undefined) {
      blocks.push({ tex: m[1].trim(), display: true });
    } else if (m[2] !== undefined) {
      blocks.push({ tex: m[2].trim(), display: false });
    }
  }
  return blocks;
}

export function extractCiteKeys(text: string): string[] {
  const keys: string[] = [];
  if (!text) return keys;
  const re = /\[(@[a-zA-Z0-9_-]+(?:\s*;\s*@[a-zA-Z0-9_-]+)*)\]/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    for (const part of m[1].split(";")) {
      const k = part.trim().replace(/^@/, "");
      if (k) keys.push(k);
    }
  }
  return keys;
}

function renderKatex(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    output: "htmlAndMathml"
  });
}

export const INLINE_TOKEN_RE_SOURCE =
  /(?<!\\)\$([^$\n]+?)(?<!\\)\$|\[([^\]\n]+?)\]\((#lab=[a-zA-Z0-9_-]+)\)|\[(@[a-zA-Z0-9_-]+(?:\s*;\s*@[a-zA-Z0-9_-]+)*)\]|\*\*(?!\s)((?:`[^`\n]+?`|(?!\*\*)[^\n])+?)(?<!\s)\*\*|(?<=^|[\s([{"'])\*(?!\s|\*)([^*\n`]+?)(?<!\s|\*)\*(?=$|[\s.,;:!?)\]}"'])|`([^`\n]+?)`/
    .source;

function renderInline(text: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Tokenize: inline math $...$, [Label](#lab=slug), [@cite], **bold**, *italic*, `code`
  const tokenRe = new RegExp(INLINE_TOKEN_RE_SOURCE, "g");

  let lastIndex = 0;
  let idx = 0;
  let m: RegExpExecArray | null;

  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > lastIndex) {
      nodes.push(text.slice(lastIndex, m.index).replace(/\\\$/g, "$"));
    }

    const k = `${keyPrefix}-${idx++}`;
    if (m[1] !== undefined) {
      const html = renderKatex(m[1].trim(), false);
      nodes.push(
        <span
          key={k}
          className="pe-math-inline"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    } else if (m[2] !== undefined && m[3] !== undefined) {
      nodes.push(
        <a key={k} href={m[3]} className="pe-inline-lab-link">
          {m[2]}
        </a>
      );
    } else if (m[4] !== undefined) {
      const citeKeys = m[4]
        .split(";")
        .map((part) => part.trim().replace(/^@/, ""))
        .filter(Boolean);
      nodes.push(
        <React.Fragment key={k}>
          {citeKeys.map((citeKey, cIdx) => {
            const cite = CITATIONS[citeKey];
            const ck = `${k}-c${cIdx}`;
            const sep = cIdx > 0 ? " " : null;
            if (cite) {
              const isExternal = cite.url.startsWith("http");
              const label = formatShortCiteLabel(cite);
              return (
                <React.Fragment key={ck}>
                  {sep}
                  <a
                    className={`pe-cite pe-cite-${cite.kind}`}
                    href={cite.url}
                    target={isExternal ? "_blank" : undefined}
                    rel={isExternal ? "noopener noreferrer" : undefined}
                    aria-label={`${label}: ${cite.title} (${cite.year})`}
                    title={`${cite.title}. ${cite.authors} (${cite.year}), ${cite.venue}${cite.idLabel ? ` [${cite.idLabel}]` : ""}`}
                  >
                    {label}
                  </a>
                </React.Fragment>
              );
            }
            return (
              <React.Fragment key={ck}>
                {sep}
                <span className="pe-cite">@{citeKey}</span>
              </React.Fragment>
            );
          })}
        </React.Fragment>
      );
    } else if (m[5] !== undefined) {
      nodes.push(<strong key={k}>{renderInline(m[5], k)}</strong>);
    } else if (m[6] !== undefined) {
      nodes.push(<em key={k}>{renderInline(m[6], k)}</em>);
    } else if (m[7] !== undefined) {
      nodes.push(<code key={k}>{m[7]}</code>);
    }

    lastIndex = tokenRe.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex).replace(/\\\$/g, "$"));
  }

  return nodes;
}

export const FormulaBlock: React.FC<{ tex: string }> = ({ tex }) => {
  const html = renderKatex(tex, true);
  return (
    <div
      className="pe-formula"
      tabIndex={0}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

export const Rich: React.FC<{ text: string; className?: string }> = ({
  text,
  className
}) => {
  if (!text) return null;

  // Split out display math $$...$$ blocks first so multi-line formulas stay intact
  const segments: { kind: "text" | "math"; content: string }[] = [];
  const dispRe = /\$\$([\s\S]+?)\$\$/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = dispRe.exec(text)) !== null) {
    if (m.index > last) {
      segments.push({ kind: "text", content: text.slice(last, m.index) });
    }
    segments.push({ kind: "math", content: m[1].trim() });
    last = dispRe.lastIndex;
  }
  if (last < text.length) {
    segments.push({ kind: "text", content: text.slice(last) });
  }

  const out: React.ReactNode[] = [];

  segments.forEach((seg, segIdx) => {
    if (seg.kind === "math") {
      out.push(<FormulaBlock key={`disp-${segIdx}`} tex={seg.content} />);
      return;
    }

    // Parse blocks separated by double newlines, and detect bullet lists
    const blocks = seg.content
      .split(/\n{2,}/)
      .map((b) => b.trim())
      .filter(Boolean);

    blocks.forEach((block, bIdx) => {
      const lines = block.split("\n").map((l) => l.trimEnd());
      const isBulletBlock = lines.every((l) => /^\s*[-*]\s+/.test(l));
      if (isBulletBlock) {
        out.push(
          <ul key={`ul-${segIdx}-${bIdx}`} className="pe-rich-list">
            {lines.map((line, lIdx) => (
              <li key={lIdx}>
                {renderInline(
                  line.replace(/^\s*[-*]\s+/, ""),
                  `li-${segIdx}-${bIdx}-${lIdx}`
                )}
              </li>
            ))}
          </ul>
        );
      } else {
        // Mixed paragraph / inline lines
        const parts: React.ReactNode[] = [];
        let listBuffer: string[] = [];
        const flushList = (keySuffix: string) => {
          if (listBuffer.length > 0) {
            parts.push(
              <ul key={`ul-${keySuffix}`} className="pe-rich-list">
                {listBuffer.map((item, i) => (
                  <li key={i}>{renderInline(item, `li-${keySuffix}-${i}`)}</li>
                ))}
              </ul>
            );
            listBuffer = [];
          }
        };

        let paraBuffer: string[] = [];
        const flushPara = (keySuffix: string) => {
          if (paraBuffer.length > 0) {
            parts.push(
              <p key={`p-${keySuffix}`}>
                {renderInline(paraBuffer.join(" "), `p-${keySuffix}`)}
              </p>
            );
            paraBuffer = [];
          }
        };

        lines.forEach((line, lIdx) => {
          if (/^\s*[-*]\s+/.test(line)) {
            flushPara(`${segIdx}-${bIdx}-${lIdx}`);
            listBuffer.push(line.replace(/^\s*[-*]\s+/, ""));
          } else {
            flushList(`${segIdx}-${bIdx}-${lIdx}`);
            paraBuffer.push(line.trim());
          }
        });
        flushPara(`${segIdx}-${bIdx}-end`);
        flushList(`${segIdx}-${bIdx}-end`);

        out.push(...parts);
      }
    });
  });

  return <div className={`pe-rich ${className || ""}`}>{out}</div>;
};
