import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, ArrowLeft, Check, RotateCcw } from "lucide-react";
import { ProcessingStageInfo } from "../types";

interface ProcessingViewProps {
  datasetName: string;
  stageInfo: ProcessingStageInfo | null;
  error?: string | null;
  onRetry?: () => void;
  onBack?: () => void;
}

// Each moving fold has a diffused body and a translucent highlight along its crest.
const auroraBackground = (
  <div className="dj-aurora" aria-hidden="true">
    <svg className="dj-aurora-lavender" viewBox="0 0 1440 900" preserveAspectRatio="none">
      <defs>
        <linearGradient id="dj-silk-lavender" x1="28%" y1="18%" x2="62%" y2="85%">
          <stop stopColor="rgba(164, 158, 186, 0.48)" />
          <stop offset="1" stopColor="rgba(210, 204, 218, 0.28)" />
        </linearGradient>
        <radialGradient id="dj-silk-light" cx="50%" cy="50%" r="54%">
          <stop stopColor="rgba(250, 245, 240, 0.65)" />
          <stop offset="1" stopColor="rgba(250, 245, 240, 0)" />
        </radialGradient>
      </defs>
      <g>
        <path fill="url(#dj-silk-lavender)" d="M-300 -240 H140 C224 192 797 24 613 379 S198 632 85 1140 H-300Z" />
        <path fill="url(#dj-silk-lavender)" d="M-300 -240 H105 C145 105 590 102 501 376 C471 137 0 531 -300 133Z" />
        <path fill="rgba(250, 246, 244, 0.6)" d="M-300 35 C-55 456 439 31 503 339 C325 165 5 660 -300 195Z" />
      </g>
      <path fill="url(#dj-silk-light)" d="M-195 125 C57 489 463 -13 509 379 C420 135 101 608 -195 125Z" />
      <path fill="url(#dj-silk-lavender)" opacity="0.48" d="M-75 -188 C-25 221 631 56 510 392 C563 107 -196 276 -75 -188Z" />
    </svg>

    <svg className="dj-aurora-indigo" viewBox="0 0 1440 900" preserveAspectRatio="none">
      <defs>
        <linearGradient id="dj-silk-indigo" x1="20%" y1="56%" x2="72%" y2="40%">
          <stop stopColor="rgba(110, 108, 140, 0.26)" />
          <stop offset="1" stopColor="rgba(110, 108, 140, 0)" />
        </linearGradient>
      </defs>
      <g>
        <path fill="url(#dj-silk-indigo)" d="M-300 570 C131 1341 243 305 945 528 C496 566 490 1083 318 1160 H-300Z" />
        <path fill="url(#dj-silk-indigo)" d="M-300 644 C83 950 162 411 577 403 C146 492 305 1097 -300 895Z" />
      </g>
      <path fill="url(#dj-silk-indigo)" opacity="0.62" d="M-212 625 C54 939 206 450 551 457 C303 464 86 1100 -212 625Z" />
      <path fill="url(#dj-silk-light)" d="M-290 583 C2 1059 358 292 898 555 C462 406 172 1220 -290 583Z" />
    </svg>

    <svg className="dj-aurora-cream" viewBox="0 0 1440 900" preserveAspectRatio="none">
      <defs>
        <radialGradient id="dj-silk-cream" cx="67%" cy="38%" r="65%">
          <stop stopColor="rgba(250, 245, 240, 0.78)" />
          <stop offset="1" stopColor="rgba(242, 228, 216, 0.40)" />
        </radialGradient>
      </defs>
      <g>
        <path fill="url(#dj-silk-cream)" d="M145 -240 H1740 V275 C1154 190 857 648 400 411 C909 400 814 32 145 -240Z" />
      </g>
      <path fill="url(#dj-silk-light)" d="M221 406 C922 382 981 120 1248 -216 C1065 317 553 494 221 406Z" />
    </svg>

    <svg className="dj-aurora-taupe" viewBox="0 0 1440 900" preserveAspectRatio="none">
      <defs>
        <linearGradient id="dj-silk-taupe" x1="27%" y1="54%" x2="82%" y2="84%">
          <stop stopColor="rgba(176, 158, 152, 0.42)" />
          <stop offset="1" stopColor="rgba(232, 216, 206, 0.30)" />
        </linearGradient>
      </defs>
      <g>
        <path fill="url(#dj-silk-taupe)" d="M1520 -240 C1482 332 878 158 844 502 S1384 551 1455 1140 H1740 V-240Z" />
        <path fill="url(#dj-silk-taupe)" d="M1740 -210 C1477 400 875 103 870 555 C981 206 1582 591 1740 20Z" />
        <path fill="rgba(250, 245, 240, 0.78)" d="M1740 -42 C1538 517 1003 126 921 542 C1186 252 1512 694 1740 210Z" />
        <path fill="url(#dj-silk-taupe)" d="M766 489 C835 868 1295 459 1357 1140 H1606 C1437 386 982 853 766 489Z" />
      </g>
      <path fill="url(#dj-silk-light)" d="M862 544 C940 119 1505 455 1648 -50 C1602 590 997 208 862 544Z" />
      <path fill="url(#dj-silk-taupe)" opacity="0.62" d="M677 458 C903 928 1379 425 1539 1080 C1282 560 857 954 677 458Z" />
      <path fill="url(#dj-silk-light)" d="M668 396 C771 918 1397 532 1395 1172 C1251 623 725 948 668 396Z" />
    </svg>
  </div>
);

function getHeadlinePhrase(progress: number): string {
  if (progress < 20) return "Unpacking your raw file...";
  if (progress < 45) return "Hunting down hidden mess...";
  if (progress < 70) return "Scrubbing every single cell...";
  if (progress < 92) return "Verifying clean data rules...";
  return "Spotless and ready.";
}

export const ProcessingView: React.FC<ProcessingViewProps> = ({
  datasetName,
  stageInfo,
  error,
  onRetry,
  onBack,
}) => {
  const isCompleted = stageInfo?.status === "completed";
  const rawTargetPct = isCompleted
    ? 100
    : Math.max(0, Math.min(99, stageInfo?.progress_pct ?? 8));

  const [displayProgress, setDisplayProgress] = useState<number>(() =>
    Math.min(rawTargetPct, 6)
  );
  const targetRef = useRef<number>(rawTargetPct);
  const completedRef = useRef<boolean>(isCompleted);

  useEffect(() => {
    targetRef.current = rawTargetPct;
    completedRef.current = isCompleted;
  }, [rawTargetPct, isCompleted]);

  useEffect(() => {
    setDisplayProgress(Math.min(rawTargetPct, 6));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetName]);

  // Smooth continuous 60fps progress interpolation across backend stage jumps
  useEffect(() => {
    if (error) return;
    let rafId = 0;
    let lastTime = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(64, Math.max(4, now - lastTime));
      lastTime = now;

      setDisplayProgress((prev) => {
        const target = targetRef.current;
        const done = completedRef.current;

        if (done) {
          const remaining = 100 - prev;
          if (remaining <= 0.35) {
            return 100;
          }
          const eased = prev + remaining * (1 - Math.exp(-dt / 24));
          return Math.min(100, Math.max(prev + dt * 0.22, eased));
        }

        const softCeiling = Math.min(91, target + 8);
        if (prev < target) {
          const alpha = 1 - Math.exp(-dt / 120);
          const next = prev + (target - prev) * alpha;
          return Math.min(95, Math.max(prev, next));
        }
        if (prev < softCeiling) {
          return Math.min(softCeiling, prev + (dt / 1000) * 3.2);
        }
        return prev;
      });

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [error]);

  const clampedPct = Math.max(0, Math.min(100, displayProgress));
  const roundedPct = Math.round(clampedPct);
  const headline = getHeadlinePhrase(clampedPct);
  const isCleanComplete = clampedPct >= 99;

  if (error) {
    return (
      <div className="dj-processing-view">
        {auroraBackground}
        <div
          className="dj-processing-card"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "18px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "8px",
                background: "rgba(109, 91, 77, 0.14)",
                border: "1px solid rgba(109, 91, 77, 0.3)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "#6D5B4D",
                flexShrink: 0,
              }}
            >
              <AlertCircle size={18} />
            </div>
            <div>
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: "12px",
                  color: "#4A4E69",
                  marginBottom: "2px",
                }}
              >
                {datasetName}
              </div>
              <h2
                style={{
                  margin: 0,
                  fontFamily: "var(--font-sans)",
                  fontSize: "1.25rem",
                  fontWeight: 600,
                  color: "#22223B",
                }}
              >
                Unable to clean this file
              </h2>
            </div>
          </div>

          <p
            style={{
              margin: 0,
              fontSize: "0.9375rem",
              lineHeight: 1.55,
              color: "#4A4E69",
              background: "#F2E9E4",
              border: "1px solid rgba(34, 34, 59, 0.12)",
              borderRadius: "8px",
              padding: "12px 14px",
            }}
          >
            {error}
          </p>

          <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
            {onRetry && (
              <button type="button" className="dj-btn dj-btn-primary" onClick={onRetry}>
                <RotateCcw size={15} />
                Try Another File
              </button>
            )}
            {onBack && (
              <button type="button" className="dj-btn dj-btn-ghost" onClick={onBack}>
                <ArrowLeft size={15} />
                Back to Dashboard
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="dj-processing-view">
      {auroraBackground}

      {/* Main Centered Processing Card (Intact) */}
      <section aria-label="Dataset cleaning progress" className="dj-processing-card">
        {/* Top Meta Row */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "16px",
            marginBottom: "18px",
          }}
        >
          <span
            style={{
              display: "inline-block",
              padding: "4px 10px",
              borderRadius: "999px",
              background: "#F2E9E4",
              border: "1px solid rgba(34, 34, 59, 0.12)",
              fontFamily: "var(--font-mono)",
              fontSize: "12px",
              fontWeight: 500,
              color: "#4A4E69",
              maxWidth: "440px",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
            title={datasetName}
          >
            {datasetName}
          </span>

          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "1.75rem",
              fontWeight: 700,
              lineHeight: 1,
              fontVariantNumeric: "tabular-nums",
              color: "#22223B",
              letterSpacing: "-0.02em",
            }}
            aria-live="polite"
          >
            {roundedPct}%
          </span>
        </div>

        {/* Crisp 3-4 Word Engaging Headline */}
        <div
          style={{
            marginBottom: "22px",
            minHeight: "32px",
            display: "flex",
            alignItems: "center",
          }}
        >
          <h1
            key={headline}
            className="dj-headline-transition"
            style={{
              margin: 0,
              display: "inline-flex",
              alignItems: "center",
              gap: "10px",
              fontFamily: "var(--font-sans)",
              fontSize: "1.35rem",
              fontWeight: 600,
              letterSpacing: "-0.015em",
              color: "#22223B",
              lineHeight: 1.3,
            }}
          >
            <span>{headline}</span>
            {isCleanComplete && (
              <span
                aria-hidden="true"
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  width: "22px",
                  height: "22px",
                  borderRadius: "999px",
                  background: "#22223B",
                  color: "#FFFFFF",
                }}
              >
                <Check size={13} strokeWidth={2.75} />
              </span>
            )}
          </h1>
        </div>

        <div
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={roundedPct}
          aria-label="Cleaning progress"
          className={isCleanComplete ? "dj-clean-finish-pulse" : ""}
          style={{
            position: "relative",
            width: "100%",
            height: "18px",
            borderRadius: "999px",
            background: "rgba(232, 224, 219, 0.85)",
            border: "1px solid rgba(74, 78, 105, 0.14)",
            overflow: "hidden",
            boxSizing: "border-box",
          }}
        >
          <div
            style={{
              position: "relative",
              width: `${clampedPct}%`,
              height: "100%",
              background: "#22223B",
              overflow: "hidden",
              zIndex: 2,
            }}
          >
            {/* Animated Sheen Wave while Active */}
            {!isCleanComplete && (
              <div
                aria-hidden="true"
                className="dj-bar-sheen"
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: 0,
                  width: "45%",
                }}
              />
            )}

            {/* Crisp Leading Scrubber Edge */}
            {clampedPct > 1.2 && clampedPct < 99.2 && (
              <div
                aria-hidden="true"
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  right: 0,
                  width: "4px",
                  background: "#FFFFFF",
                  boxShadow: "0 0 8px rgba(255, 255, 255, 0.85)",
                }}
              />
            )}
          </div>
        </div>

        {/* Minimalist RAW / CLEAN Finish Ticks */}
        <div
          style={{
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            marginTop: "6px",
          }}
        >
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "flex-start",
              gap: "3px",
            }}
          >
            <span
              style={{
                width: "1.5px",
                height: "4px",
                background: "rgba(34, 34, 59, 0.3)",
                marginLeft: "4px",
              }}
            />
            <span
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "11px",
                fontWeight: 500,
                letterSpacing: "0.05em",
                color: "#4A4E69",
              }}
            >
              RAW
            </span>
          </div>

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "flex-end",
              gap: "3px",
            }}
          >
            <span
              style={{
                width: "1.5px",
                height: "4px",
                background: isCleanComplete ? "#22223B" : "rgba(34, 34, 59, 0.3)",
                marginRight: "4px",
              }}
            />
            <span
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "11px",
                fontWeight: isCleanComplete ? 600 : 500,
                letterSpacing: "0.05em",
                color: isCleanComplete ? "#22223B" : "#4A4E69",
              }}
            >
              CLEAN
            </span>
          </div>
        </div>
      </section>
    </div>
  );
};
