import React from "react";

interface BrandLogoProps {
  size?: number;
  className?: string;
  label?: string;
  active?: boolean;
}

// The gap at the bottom of the D lets the hook of the J pass in front.
const dPath = "M9.6 20H7V7H13A6.5 6.5 0 0 1 16.25 19.13";
const jPath = "M24.5 7V19A5.75 5.75 0 0 1 13 19V15";

export const BrandLogo: React.FC<BrandLogoProps> = ({
  size = 30,
  className = "",
  label = "The Data Janitor logo",
  active = false,
}) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`dj-monogram ${className}`.trim()}
      aria-label={label}
    >
      <rect
        x="1.33"
        y="1.33"
        width="29.34"
        height="29.34"
        rx="7.56"
        fill="#22223B"
        stroke={active ? "#F2E9E4" : "#4A4E69"}
        strokeWidth="1.11"
      />
      <g stroke="#F2E9E4" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d={dPath} />
        <path d={jPath} />
        <path d="M18.75 24.75A5.75 5.75 0 0 1 13 19V15" stroke="#9A8C98" />
        <g className="dj-monogram-glint" stroke="#FFFFFF">
          <path d={dPath} pathLength="100" />
          <path d={jPath} pathLength="100" />
        </g>
      </g>
    </svg>
  );
};
