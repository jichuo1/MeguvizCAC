#pragma once
#include "sequence.h"
enum class SourceProfile { both, standard, recall };
void score_native(const std::filesystem::path& model, const std::filesystem::path& pack, std::ostream& out,
                  bool promotion, bool actions_only, bool trace, SourceProfile profile, SequenceWork* work);
struct JointWork {
    U64 full_positions = 0, source_positions = 0, shared_positions = 0;
};
void score_joint(const std::filesystem::path& source, const std::filesystem::path& promo,
                 const std::filesystem::path& pack, std::ostream& out, bool actions_only, JointWork& work);
