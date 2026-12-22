import React, { useEffect, useRef, useState } from "react";
import { Send, X } from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import type { ChatMessage } from "../types";

interface AiAssistantProps {
  messages: ChatMessage[];
  suggestedQuestions: string[];
  onAsk: (question: string) => Promise<void>;
  busy: boolean;
  disabled?: boolean;
  onClose?: () => void;
}

const renderInline = (text: string): React.ReactNode => {
  const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
      return (
        <strong key={i} style={{ fontWeight: 700, color: "inherit" }}>
          {tok.slice(2, -2)}
        </strong>
      );
    }
    if (tok.startsWith("`") && tok.endsWith("`") && tok.length > 2) {
      return (
        <code
          key={i}
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: "0.9em",
            background: "rgba(34, 34, 59, 0.08)",
            padding: "1px 5px",
            borderRadius: 4,
          }}
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{tok}</React.Fragment>;
  });
};

const renderMarkdownContent = (raw: string): React.ReactNode => {
  const lines = raw.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i++;
      continue;
    }

    if (line.startsWith("|") && i + 1 < lines.length && /^\|[\s:-|]+\|$/.test(lines[i + 1].trim())) {
      const headers = line
        .split("|")
        .slice(1, -1)
        .map((c) => c.trim());
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(
          lines[i]
            .trim()
            .split("|")
            .slice(1, -1)
            .map((c) => c.trim())
        );
        i++;
      }
      blocks.push(
        <div key={`tbl-${i}`} style={{ overflowX: "auto", margin: "5px 0" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
            <thead>
              <tr style={{ borderBottom: "1px solid var(--border-strong)", textAlign: "left" }}>
                {headers.map((h, hi) => (
                  <th key={hi} style={{ padding: "4px 6px", fontWeight: 700, color: "var(--ink-primary)" }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri} style={{ borderBottom: "1px solid var(--border)" }}>
                  {r.map((cell, ci) => (
                    <td key={ci} style={{ padding: "4px 6px", color: "var(--ink-secondary)" }}>
                      {renderInline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i++;
      }
      blocks.push(
        <ol key={`ol-${i}`} style={{ margin: "3px 0", paddingLeft: 19, display: "flex", flexDirection: "column", gap: 4 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ lineHeight: 1.45 }}>
              {renderInline(it)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    if (/^[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
        i++;
      }
      blocks.push(
        <ul key={`ul-${i}`} style={{ margin: "3px 0", paddingLeft: 17, display: "flex", flexDirection: "column", gap: 4 }}>
          {items.map((it, idx) => (
            <li key={idx} style={{ lineHeight: 1.45 }}>
              {renderInline(it)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    if (/^#{1,3}\s+/.test(line)) {
      blocks.push(
        <div key={`h-${i}`} style={{ fontWeight: 700, fontSize: "0.88rem", marginTop: 2 }}>
          {renderInline(line.replace(/^#{1,3}\s+/, ""))}
        </div>
      );
      i++;
      continue;
    }

    blocks.push(
      <div key={`p-${i}`} style={{ lineHeight: 1.5 }}>
        {renderInline(line)}
      </div>
    );
    i++;
  }

  return <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>{blocks}</div>;
};

export const AiAssistant: React.FC<AiAssistantProps> = ({
  messages,
  suggestedQuestions,
  onAsk,
  busy,
  disabled,
  onClose,
}) => {
  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, busy]);

  const submit = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed || busy || disabled) return;
    setInput("");
    await onAsk(trimmed);
  };

  return (
    <aside
      aria-label="Verification & Readiness Assistant"
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        minHeight: 0,
      }}
    >
      {/* Copilot Header */}
      <div
        className="dj-assistant-header"
        style={{
          padding: "13px 16px",
          borderBottom: "1px solid var(--border-strong)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
          background: "var(--surface-paper)",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
          <BrandLogo size={32} active={busy} label="Verification Assistant Icon" />
          <div style={{ minWidth: 0 }}>
            <div style={{ fontWeight: 700, fontSize: "0.95rem", lineHeight: 1.25, color: "var(--ink-primary)" }}>
              Verification Assistant
            </div>
            <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)", lineHeight: 1.25 }}>
              Checks changes, flags &amp; readiness
            </div>
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            className="dj-btn dj-assistant-close-btn"
            onClick={onClose}
            aria-label="Close assistant"
            style={{ minHeight: 32, padding: "4px 8px" }}
          >
            <X size={15} />
          </button>
        )}
      </div>

      {/* Independently Scrollable Message Stream */}
      <div
        ref={scrollRef}
        style={{
          flex: 1,
          minHeight: 0,
          overflowY: "auto",
          padding: "16px",
          background: "var(--surface-canvas)",
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
        {messages.length === 0 && (
          <div style={{ fontSize: "0.86rem", color: "var(--ink-secondary)", lineHeight: 1.55 }}>
            <div style={{ marginBottom: 8 }}>
              <strong style={{ color: "var(--ink-primary)", fontSize: "0.94rem" }}>
                Ask about your cleaned data
              </strong>
            </div>
            Check what changed in a column, why rows were flagged, or whether your file is ready to export.
          </div>
        )}
        <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
          {suggestedQuestions.slice(0, 4).map((q) => (
            <button
              key={q}
              type="button"
              disabled={busy || disabled}
              onClick={() => submit(q)}
              style={{
                textAlign: "left",
                padding: "9px 12px",
                borderRadius: 6,
                border: "1px solid var(--border-strong)",
                background: "var(--surface-elevated)",
                fontSize: "0.83rem",
                color: "var(--ink-primary)",
                fontWeight: 500,
                lineHeight: 1.4,
              }}
            >
              {q}
            </button>
          ))}
        </div>

        {messages.map((m, idx) => {
          const isUser = m.role === "user";
          if (isUser) {
            return (
              <div
                key={idx}
                style={{
                  alignSelf: "flex-end",
                  maxWidth: "88%",
                  padding: "9px 13px",
                  borderRadius: 8,
                  fontSize: "0.86rem",
                  lineHeight: 1.45,
                  background: "var(--indigo-900)",
                  color: "var(--surface-canvas)",
                  wordBreak: "break-word",
                }}
              >
                {m.content}
              </div>
            );
          }

          return (
            <div
              key={idx}
              style={{
                background: "var(--surface-elevated)",
                border: "1px solid var(--border)",
                borderLeft: "3px solid var(--indigo-900)",
                borderRadius: 6,
                padding: "10px 12px",
                fontSize: "0.86rem",
                lineHeight: 1.5,
                color: "var(--ink-primary)",
                wordBreak: "break-word",
              }}
            >
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: "0.7rem",
                  fontWeight: 700,
                  letterSpacing: "0.06em",
                  color: "var(--slate-700)",
                  textTransform: "uppercase",
                  marginBottom: 5,
                }}
              >
                Assistant{m.meta?.ai_mode === "fallback" ? " · Local answer" : ""}
              </div>
              {m.meta?.ai_mode === "fallback" && m.meta.ai_notice && !m.meta.ai_notice.includes("no API key") && (
                <div style={{ marginBottom: 6, fontSize: "0.8rem" }}>
                  {m.meta.ai_notice.includes("429") ? "AI rate limit reached." :
                    m.meta.ai_notice.includes("timed out") ? "AI request timed out." : "AI service unavailable."}
                  {" "}Using the worksheet’s local results.
                </div>
              )}
              {renderMarkdownContent(m.content)}
            </div>
          );
        })}

        {busy && (
          <div style={{ fontSize: "0.82rem", color: "var(--ink-secondary)", fontStyle: "italic" }}>
            Checking dataset audit...
          </div>
        )}
      </div>

      {/* Visually Separated Flush Composer Footer */}
      <div
        role="region"
        aria-label="Ask verification assistant"
        style={{
          display: "flex",
          gap: 9,
          padding: "14px 16px 26px",
          borderTop: "1.5px solid var(--border-strong)",
          background: "var(--surface-paper)",
          flexShrink: 0,
        }}
      >
        <input
          id="assistant-question-input"
          type="text"
          maxLength={1000}
          autoComplete="off"
          aria-autocomplete="none"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit(input);
            }
          }}
          placeholder="Ask about changes or readiness..."
          style={{
            flex: 1,
            minWidth: 0,
            minHeight: 46,
            padding: "10px 14px",
            borderRadius: 7,
            border: "1.5px solid var(--border-strong)",
            background: "var(--surface-elevated)",
            color: "var(--ink-primary)",
            fontSize: "0.91rem",
            outline: "none",
          }}
        />
        <button
          type="button"
          onClick={() => submit(input)}
          disabled={busy || disabled || !input.trim()}
          className="dj-btn dj-btn-primary"
          style={{ minHeight: 46, minWidth: 46, padding: "10px 15px" }}
          aria-label="Send question"
        >
          <Send size={17} />
        </button>
      </div>
    </aside>
  );
};
