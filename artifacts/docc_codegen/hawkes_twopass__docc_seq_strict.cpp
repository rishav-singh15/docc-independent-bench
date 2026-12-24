// hawkes_twopass / docc_seq_strict: incorrect
// output 0: got 1434.6618200686771, expected 235.42922038618076 (1/1 entries off)

#include "hawkes_twopass_sdfg.h"

extern "C" void hawkes_twopass_sdfg(double *t, int64_t n, double T, double mu, double alpha, double beta, double *R, int64_t _s0, double *_docc_ret_0)
{
    int64_t i_0;
    double _tmp_9;
    double _tmp_8;
    double _tmp_5;
    double tmp_15;
    double _tmp_6;
    double tmp_16;
    double tmp_0;
    double comp;
    double tmp_11;
    int64_t i;
    double tmp_12;
    double tmp_17;
    double tmp_8;
    double _tmp_3;
    double tmp_4;
    double tmp_5;
    double _tmp_1;
    double ll;
    double tmp_9;
    double tmp_13;
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        (reinterpret_cast<double *>(R))[0] = _out;
    }
    for(i = 0;i < -1 + n;i = 1 + i)
    {
        {
            double _in = beta;
            double _out;

            _out = -_in;

            tmp_0 = _out;
        }
        {
            double _in1 = (reinterpret_cast<double *>(t))[1 + i];
            double _in2 = (reinterpret_cast<double *>(t))[i];
            double _out;

            _out = _in1 - _in2;

            tmp_4 = _out;
        }
        {
            double _in1 = tmp_0;
            double _in2 = tmp_4;
            double _out;

            _out = _in1 * _in2;

            tmp_5 = _out;
        }
        {
            double _in1 = tmp_5;
            double _out;

            {
                _out = exp(_in1);
            }

            _tmp_1 = _out;
        }
        {
            double _in1 = 1.0;
            double _in2 = (reinterpret_cast<double *>(R))[i];
            double _out;

            _out = _in1 + _in2;

            tmp_8 = _out;
        }
        {
            double _in1 = _tmp_1;
            double _in2 = tmp_8;
            double _out;

            _out = _in1 * _in2;

            (reinterpret_cast<double *>(R))[1 + i] = _out;
        }
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        ll = _out;
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        comp = _out;
    }
    for(i_0 = 0;i_0 < n;i_0 = 1 + i_0)
    {
        {
            double _in1 = alpha;
            double _in2 = beta;
            double _out;

            _out = _in1 * _in2;

            tmp_9 = _out;
        }
        {
            double _in1 = tmp_9;
            double _in2 = (reinterpret_cast<double *>(R))[i_0];
            double _out;

            _out = _in1 * _in2;

            tmp_11 = _out;
        }
        {
            double _in1 = mu;
            double _in2 = tmp_11;
            double _out;

            _out = _in1 + _in2;

            tmp_12 = _out;
        }
        {
            double _in1 = tmp_12;
            double _out;

            {
                _out = log(_in1);
            }

            _tmp_3 = _out;
        }
        {
            double _in1 = ll;
            double _in2 = _tmp_3;
            double _out;

            _out = _in1 + _in2;

            ll = _out;
        }
        {
            double _in = beta;
            double _out;

            _out = -_in;

            tmp_13 = _out;
        }
        {
            double _in1 = T;
            double _in2 = (reinterpret_cast<double *>(t))[i_0];
            double _out;

            _out = _in1 - _in2;

            tmp_15 = _out;
        }
        {
            double _in1 = tmp_13;
            double _in2 = tmp_15;
            double _out;

            _out = _in1 * _in2;

            tmp_16 = _out;
        }
        {
            double _in1 = tmp_16;
            double _out;

            {
                _out = exp(_in1);
            }

            _tmp_5 = _out;
        }
        {
            double _in1 = 1.0;
            double _in2 = _tmp_5;
            double _out;

            _out = _in1 - _in2;

            _tmp_6 = _out;
        }
        {
            double _in1 = 0.0;
            double _in2 = _tmp_6;
            double _out;

            _out = _in1 + _in2;

            comp = _out;
        }
    }
    {
        double _in1 = mu;
        double _in2 = T;
        double _out;

        _out = _in1 * _in2;

        tmp_17 = _out;
    }
    {
        double _in1 = ll;
        double _in2 = tmp_17;
        double _out;

        _out = _in1 - _in2;

        _tmp_8 = _out;
    }
    {
        double _in1 = alpha;
        double _in2 = comp;
        double _out;

        _out = _in1 * _in2;

        _tmp_9 = _out;
    }
    {
        double _in1 = _tmp_8;
        double _in2 = _tmp_9;
        double _out;

        _out = _in1 - _in2;

        (reinterpret_cast<double *>(_docc_ret_0))[0] = _out;
    }
    return ;

}
