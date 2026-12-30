#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

constexpr int UNKNOWN_TOKEN = 0;
constexpr int BOS_TOKEN = 1;
constexpr int EOS_TOKEN = 2;

class Tokenizer {
public:
    explicit Tokenizer(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Não foi possível abrir " + path);
        pieces_.resize(readInt(file));
        for (size_t token = 0; token < pieces_.size(); ++token) {
            pieces_[token].resize(readInt(file));
            file.read(&pieces_[token][0], pieces_[token].size());
            tokens_.emplace(pieces_[token], token);
        }
        const int mergeCount = readInt(file);
        for (int rank = 0; rank < mergeCount; ++rank) {
            const int left = readInt(file), right = readInt(file), merged = readInt(file);
            merges_.emplace(pairKey(left, right), Merge{rank, merged});
        }
    }

    std::vector<int> encode(const std::string& text) const {
        if (text.empty()) return {BOS_TOKEN};
        const std::string prefixed = " " + text;
        std::vector<int> tokens;
        for (size_t start = 0; start < prefixed.size();) {
            size_t end = start + 1;
            while (end < prefixed.size() && isContinuationByte(prefixed[end])) ++end;
            appendCharacter(prefixed.substr(start, end - start), tokens);
            start = end;
        }
        while (applyBestMerge(tokens)) {}
        return tokens;
    }

    const std::string& decode(int token) const { return pieces_.at(token); }

private:
    struct Merge {
        int rank, merged;
    };

    static int32_t readInt(std::ifstream& file) {
        int32_t value;
        if (!file.read(reinterpret_cast<char*>(&value), sizeof(value)))
            throw std::runtime_error("Vocabulário incompleto");
        return value;
    }

    static bool isContinuationByte(char byte) { return (byte & 0xC0) == 0x80; }

    static uint64_t pairKey(int left, int right) {
        return static_cast<uint64_t>(left) << 32 | static_cast<uint32_t>(right);
    }

    void appendCharacter(const std::string& character, std::vector<int>& tokens) const {
        const auto match = tokens_.find(character);
        const int token = match == tokens_.end() ? UNKNOWN_TOKEN : match->second;
        const bool repeatedUnknown =
            token == UNKNOWN_TOKEN && !tokens.empty() && tokens.back() == UNKNOWN_TOKEN;
        if (!repeatedUnknown) tokens.push_back(token);
    }

    bool applyBestMerge(std::vector<int>& tokens) const {
        const Merge* best = nullptr;
        size_t bestIndex = 0;
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            const auto match = merges_.find(pairKey(tokens[i], tokens[i + 1]));
            if (match == merges_.end() || (best && match->second.rank >= best->rank)) continue;
            best = &match->second;
            bestIndex = i;
        }
        if (!best) return false;
        tokens[bestIndex] = best->merged;
        tokens.erase(tokens.begin() + bestIndex + 1);
        return true;
    }

    std::vector<std::string> pieces_;
    std::unordered_map<std::string, int> tokens_;
    std::unordered_map<uint64_t, Merge> merges_;
};
