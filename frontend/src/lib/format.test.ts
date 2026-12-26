import { describe, expect, it } from "vitest";

import { algorithmLabel, humanize, num, outputSpaceLabel, pct, signed, simTimeLong } from "./format";

describe("format", () => {
  it("formats probabilities and missing values", () => {
    expect(pct(0.1767)).toBe("17.7%");
    expect(pct(null)).toBe("—");
    expect(num(undefined)).toBe("—");
    expect(signed(0.25)).toMatch(/^\+0\.250$/);
  });

  it("never describes log-odds or decision scores as percentage points", () => {
    for (const s of ["log_odds", "decision_score", "probability", "calibrated_log_odds", "something_else"]) {
      expect(outputSpaceLabel(s).toLowerCase()).not.toContain("percentage point");
    }
    expect(outputSpaceLabel("log_odds")).toMatch(/log-odds/i);
  });

  it("keeps acronyms and algorithm names readable", () => {
    expect(humanize("nlp")).toBe("NLP");
    expect(humanize("tfidf_unigram")).toBe("TF-IDF unigram");
    expect(algorithmLabel("svm")).toBe("SVM (RBF)"); // the supervised SVM is SVC(kernel="rbf")
    expect(algorithmLabel("hist_gradient_boosting")).toBe("Histogram gradient boosting");
  });

  it("shows simulated timestamps without time-zone conversion", () => {
    expect(simTimeLong("2025-01-01T06:00:00")).toBe("2025-01-01 06:00");
  });
});
