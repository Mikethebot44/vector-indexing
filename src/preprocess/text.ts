export type TextPreprocessOptions = {
  lowercase?: boolean;
  trim?: boolean;
  collapseWhitespace?: boolean;
};

export function normalizeText(input: string, opts: TextPreprocessOptions = {}): string {
  const { lowercase = true, trim = true, collapseWhitespace = true } = opts;
  let s = input;
  if (trim) s = s.trim();
  if (collapseWhitespace) s = s.replace(/\s+/g, " ");
  if (lowercase) s = s.toLowerCase();
  return s;
}



