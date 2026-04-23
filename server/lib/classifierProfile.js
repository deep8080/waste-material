/**
 * MongoDB filter for prediction documents by UI classifier profile.
 * Municipal includes legacy docs with no classifierProfile field.
 */
export function profileMatch(classifierProfile) {
  if (classifierProfile === "underwater") {
    return { classifierProfile: "underwater" };
  }
  if (classifierProfile === "municipal") {
    return {
      $or: [
        { classifierProfile: { $exists: false } },
        { classifierProfile: "municipal" },
      ],
    };
  }
  return {};
}
