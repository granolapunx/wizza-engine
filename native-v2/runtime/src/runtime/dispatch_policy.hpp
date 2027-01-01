#pragma once
#include <algorithm>
#include <cstdint>

namespace wizza::runtime {
// Dispatch costs must be compared at similar cache occupancy. Only measure
// steady widths, and make a fresh comparison once a much longer sparse
// attention span has been reached. No synthetic model work.
class DispatchRace {
public:
    enum Mode { Prefix, Partial, Trunk };
    static const char* name(Mode m) {
        return m==Prefix?"prefix":m==Partial?"partial":"trunk";
    }
    void advance(bool verify,int pos,unsigned used,unsigned capacity) {
        if(!verify) {ready=true;return;}
        unsigned band=pos>=65536?3u:pos>=16384?2u:pos>=4096?1u:0u;
        // A single short trip across a bucket boundary should not force
        // a long run of cold captures. Revisit only on sustained changes.
        if(!visits) region=band;
        if(band!=region && attempts==18) {
            if(++away>=48) {
                region=band;away=0;visits=0;attempts=0;
                ready=false;
            }
        } else away=0;
        ++visits;
        ready=ready || (visits>=12 && (!capacity || used>=capacity-capacity/10)) || visits>=48;
    }
    bool measuring() const {return ready && attempts<18;}
    bool settled() const {return attempts==18;}
    void set_allow_trunk(bool allow) { allow_trunk = allow; }
    Mode choice() const {
        Mode m = winner;
        if (measuring()) {
            const int arm = attempts % 3;
            m = Mode((attempts / 3) % 2 ? 2 - arm : arm);
        }
        return (!allow_trunk && m == Trunk) ? Prefix : m;
    }
    bool record(double ms) {
        if(!measuring() || !(ms>0)) return false;
        if(attempts>=3) times[choice()][attempts/3-1]=ms;
        if(++attempts<18) return false;
        for(auto &arm:times) std::sort(arm,arm+5);
        Mode best=winner;
        for(Mode m:{Prefix,Partial,Trunk}) {
            if (!allow_trunk && m == Trunk) continue;
            if(median(m)<median(best)) best=m;
        }
        if(median(best)<median(winner)*.97) winner=best;
        return true;
    }
    double median(Mode m) const {return times[m][2];}
private:
    unsigned region=0,away=0,visits=0;
    bool ready=false;
    bool allow_trunk=true;
    int attempts=0;
    Mode winner=Prefix;
    double times[3][5]{};
};
}
