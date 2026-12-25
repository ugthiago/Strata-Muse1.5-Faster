#include "glimmer_ram_checkpoint_policy.hpp"
#include <cassert>
#include <iostream>
using namespace glimmer_ram_policy;
struct Checkpoint {
    std::vector<int32_t> ids;
    int committed;
    std::size_t bytes;
    std::uint64_t stamp;
};
int main() {
    std::vector<Checkpoint> c;
    std::uint64_t tick=0;
    std::size_t used=0;
    const std::size_t budget=8192ull*1024*1024;
    auto save=[&](int n,int token=7){
        std::vector<int32_t> ids(static_cast<size_t>(n),token);
        std::size_t bytes=130000000ull+static_cast<std::size_t>(n)*4200;
        auto evict=[&](std::size_t i){used-=c[i].bytes;c.erase(c.begin()+i);};
        auto replace=replace_index(c,ids);
        if (replace<c.size()) evict(replace);
        while (!c.empty() && (used+bytes>budget || c.size()>=kMaxSlots)) evict(lru_index(c));
        if(bytes<=budget){c.push_back({std::move(ids),n,bytes,++tick});used+=bytes;}
        assert(used<=budget && c.size()<=kMaxSlots);
    };
    int seq[]={13824,15053,15076,18017,19763,21360,23063,35895,52535,65471,83134,98754,104023,116825,129547,151269,163875,165535,166531,169437,170968,171538,171631};
    for(auto n:seq)save(n);
    std::vector<int32_t> rewind(167483,7); int best=0;
    for(const auto& r:c)if(r.committed<static_cast<int>(rewind.size()) && related(r.ids,rewind))best=std::max(best,r.committed);
    assert(best==166531);
    std::cout<<"Observed rewind: compatible anchor "<<best<<" / "<<rewind.size()<<" ("<<(100.0*best/rewind.size())<<"%), remaining "<<rewind.size()-best<<" tokens; slots "<<c.size()<<"\n";
    save(167483,8); // unrelated conversation in same band must not replace original chain
    bool original=false, other=false;
    for(auto& r:c){if(r.committed==best && r.ids[0]==7)original=true;if(r.ids[0]==8)other=true;}
    assert(original && other);
    for(int n=180000;n<500000;n+=16384)save(n);
    assert(used<=budget && c.size()<=kMaxSlots);
    std::cout<<"Budget, LRU and independent-prefix tests PASS\n";
}

